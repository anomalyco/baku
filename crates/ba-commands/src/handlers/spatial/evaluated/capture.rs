//! Fixed render stacks can share a local mesh for the duration of a sweep.
//! Dynamic stacks keep Blender's evaluated triangle indices (even a quad's
//! diagonal can change per pose). Never take an evaluated handle across seeks.
use super::super::evaluate::{Collider, check_mesh};
use super::{Geometry, snapshot, validation};
use crate::handlers::asset::rna::R;
use ba_eval_gpu::{Mesh, Modifier};
use ba_protocol::CommandError;
use glam::{DMat4, DVec3, Vec3};
use std::sync::Arc;

pub(super) enum Source {
    Blender,
    Fixed {
        world: DMat4,
        geometry: Arc<Geometry>,
    },
    Rig(Box<Rig>),
}

pub(super) struct Rig {
    collider: Collider,
    base: Mesh,
    modifiers: Vec<Modifier>,
    frames: Vec<Local>,
    valid: bool,
}

struct Local {
    world: DMat4,
    coords: Vec<f32>,
    triangles: Vec<i32>,
}

fn evaluated(name: &str) -> Result<(R, R), String> {
    let ctx = R::context()?;
    let obj = ctx
        .ptr("scene")?
        .ptr("objects")?
        .named(name)?
        .ok_or("missing object")?;
    let graph = ctx.call("evaluated_depsgraph_get", &[])?;
    Ok((obj.call("evaluated_get", &[graph])?, graph))
}

impl Source {
    pub(super) fn prepare(scene: R, name: &str, gpu: bool) -> Result<Self, String> {
        let obj = scene.ptr("objects")?.named(name)?.ok_or("missing object")?;
        check_mesh(obj)?;
        if obj.string("instance_type")? != "NONE" {
            return Ok(Self::Blender);
        }
        let mut fixed = true;
        let mut armature = false;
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
                "ARMATURE" => {
                    armature = true;
                    fixed = false;
                }
                "DISPLACE" | "SMOOTH" | "CORRECTIVE_SMOOTH" => fixed = false,
                _ => return Ok(Self::Blender),
            }
        }
        if fixed {
            // Only object-local finishing modifiers with immutable inputs.
            // check_mesh excluded shape keys, animation of mesh/modifiers,
            // implicit deform parents and linked/override data.
            let world = evaluated(name)?.0.matrix("matrix_world")?.as_dmat4();
            let geometry = Geometry::object(obj, DMat4::IDENTITY, 0)?;
            if geometry.faces.is_empty() || geometry.points.iter().any(|p| !p.is_finite()) {
                return Ok(Self::Blender);
            }
            return Ok(Self::Fixed { world, geometry });
        }
        if !gpu || !armature {
            return Ok(Self::Blender);
        }
        let graph = R::context()?.call("evaluated_depsgraph_get", &[])?;
        let (collider, base, modifiers) = Collider::read(obj, graph)?;
        Ok(Self::Rig(Box::new(Rig {
            collider,
            base,
            modifiers,
            frames: Vec::new(),
            valid: true,
        })))
    }

    pub(super) fn read(&mut self, scene: R, name: &str) -> Result<Arc<Geometry>, CommandError> {
        match self {
            Self::Fixed { world, geometry } => {
                let current = evaluated(name)
                    .and_then(|(o, _)| o.matrix("matrix_world"))
                    .map_err(validation)?;
                if current.as_dmat4() == *world {
                    return Ok(geometry.clone());
                }
            }
            Self::Rig(rig) => return rig.capture(name).map_err(validation),
            Self::Blender => (),
        }
        snapshot(scene, name)
    }
}

impl Rig {
    fn capture(&mut self, name: &str) -> Result<Arc<Geometry>, String> {
        let (obj, graph) = evaluated(name)?;
        let world = obj.matrix("matrix_world")?.as_dmat4();
        let data = obj.ptr("data")?;
        data.invoke("calc_loop_triangles")?;
        let coords = data.ptr("vertices")?.floats("co", 3)?;
        let triangles = data.ptr("loop_triangles")?.ints("vertices", 3)?;
        if triangles.is_empty()
            || !world.is_finite()
            || coords.iter().any(|x| !x.is_finite())
            || triangles.iter().any(|&i| i as usize >= coords.len() / 3)
        {
            return Err(format!("{name}: expected a nonempty finite triangle mesh"));
        }
        if self.valid && !self.frames.is_empty() {
            if let Ok(pose) = self.collider.pose(graph) {
                let mut armatures = pose.armatures.into_iter();
                for m in &mut self.modifiers {
                    if let Modifier::Armature {
                        poses, rig_to_mesh, ..
                    } = m
                    {
                        let (palette, space) = armatures.next().ok_or("missing pose palette")?;
                        poses.push(palette);
                        rig_to_mesh.push(space);
                    }
                }
            } else {
                self.valid = false;
            }
        }
        self.frames.push(Local {
            world,
            coords,
            triangles,
        });
        // Charge the pending geometry to the chunk budget in the caller.
        Ok(Arc::default())
    }

    pub(super) fn elements(&self) -> usize {
        self.frames
            .last()
            .map_or(0, |f| (f.coords.len() + f.triangles.len()) / 3)
    }

    pub(super) fn finish(&mut self, allow_gpu: bool) -> (Vec<Arc<Geometry>>, bool) {
        let frames = std::mem::take(&mut self.frames);
        let gpu = if allow_gpu && self.valid && frames.len() > 1 {
            ba_eval_gpu::evaluate(
                &self.base,
                &self.modifiers,
                frames.len(),
                ba_eval_gpu::DEFAULT_BUDGET,
            )
            .ok()
        } else {
            None
        };
        let n = gpu
            .as_ref()
            .map_or(0, |out| out.positions.len() / frames.len());
        let meshes = frames
            .into_iter()
            .enumerate()
            .map(|(i, local)| {
                let Local {
                    world,
                    coords,
                    triangles,
                } = local;
                let transform =
                    |p: &[f32; 3]| world.transform_point3(Vec3::from_array(*p).as_dvec3());
                let points: Vec<_> = coords.as_chunks::<3>().0.iter().map(transform).collect();
                let forecast = gpu.as_ref().filter(|_| points.len() == n).and_then(|out| {
                    let predicted = out.positions[i * n..(i + 1) * n]
                        .iter()
                        .map(transform)
                        .collect::<Vec<_>>();
                    Forecast::new(predicted, &points)
                });
                let reflected = world.determinant() < 0.;
                let faces = triangles
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| {
                        let mut face = t.map(|j| j as usize);
                        if reflected {
                            face.swap(1, 2);
                        }
                        face
                    })
                    .collect();
                Arc::new(Geometry {
                    points,
                    faces,
                    forecast,
                    ..Default::default()
                })
            })
            .collect();
        (meshes, gpu.is_some())
    }
}

/// The GPU computes a pose envelope for the broad phase. Certify its
/// error in world space against the evaluated coordinates: there is no
/// universal f32 epsilon for scaled rigs, and poses can change diagonals.
pub(super) struct Forecast {
    points: Vec<DVec3>,
    error: f64,
}

impl Forecast {
    fn new(points: Vec<DVec3>, exact: &[DVec3]) -> Option<Self> {
        let mut error = 0f64;
        for (p, q) in points.iter().zip(exact) {
            if !p.is_finite() {
                return None;
            }
            error = error.max((*p - *q).abs().max_element());
        }
        Some(Self { points, error })
    }
}

impl Geometry {
    /// A vertex belonging to a triangle gives a real upper bound against
    /// the other surface. Clip only when whole-mesh separation is proven;
    /// penetration witnesses depend on the full, canonical BVH order.
    pub(super) fn clipped_gap(&self, other: &Self) -> Option<f64> {
        let forecast = self.forecast.as_ref()?;
        let (lo, hi) = other
            .points
            .iter()
            .fold((DVec3::MAX, DVec3::MIN), |(lo, hi), &p| {
                (lo.min(p), hi.max(p))
            });
        let distance = |p: DVec3| (lo - p).max(p - hi).max(DVec3::ZERO).length_squared();
        let mut best = f64::INFINITY;
        let mut index = 0;
        let mut min = DVec3::MAX;
        let mut max = DVec3::MIN;
        for &face in &self.faces {
            let j = face[0];
            let p = forecast.points[j];
            let d = distance(p);
            if d < best {
                best = d;
                index = j;
            }
            for k in face {
                min = min.min(forecast.points[k]);
                max = max.max(forecast.points[k]);
            }
        }
        let scale = hi
            .abs()
            .max(lo.abs())
            .max(min.abs())
            .max(max.abs())
            .max_element()
            .max(1.);
        let guard = forecast.error + 256. * f64::EPSILON * scale;
        if (min - hi).max(lo - max).max_element() <= guard {
            return None;
        }
        // Use authored triangle vertices on both sides. A loose point
        // (or a rounded point-to-plane projection) is not a safe witness.
        let radius = other
            .faces
            .iter()
            .map(|face| self.points[index].distance_squared(other.points[face[0]]))
            .fold(f64::INFINITY, f64::min)
            .sqrt()
            + guard;
        if !radius.is_finite() {
            return None;
        }
        // One six-bit outcode per predicted vertex. A shared outside
        // halfspace excludes the complete triangle, never just its corners.
        let codes = forecast
            .points
            .iter()
            .map(|&p| {
                p.cmplt(lo - DVec3::splat(radius)).bitmask()
                    | (p.cmpgt(hi + DVec3::splat(radius)).bitmask() << 3)
            })
            .collect::<Vec<_>>();
        let kept = self
            .faces
            .iter()
            .copied()
            .filter(|&[a, b, c]| codes[a] & codes[b] & codes[c] == 0)
            .collect::<Vec<_>>();
        if kept.is_empty() || kept.len() * 2 > self.faces.len() {
            return None;
        }
        let part = super::Surface::build(&self.points, &kept, false);
        Some(part.separated_gap(other.surface()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_error_envelope_keeps_the_true_nearest_triangle() {
        // A deliberately wrong prediction puts the nearest face outside
        // the radius seeded by its neighbour. Loose vertices aren't valid
        // witnesses; distant triangles should still be removed.
        let mesh = |xs: &[f64]| {
            let mut g = Geometry::default();
            for &x in xs {
                let start = g.points.len();
                g.points.extend([
                    DVec3::new(x, 0., 0.),
                    DVec3::new(x, 1., 0.),
                    DVec3::new(x, 0., 1.),
                ]);
                g.faces.push([start, start + 1, start + 2]);
            }
            g
        };
        let mut rig = mesh(&[0.002, 0.003, 2., 3., 4., 5.]);
        let target = mesh(&[0.]);
        let mut prediction = rig.points.clone();
        for p in &mut prediction[..3] {
            p.x += 0.002;
        }
        rig.forecast = Forecast::new(prediction, &rig.points);
        assert_eq!(rig.clipped_gap(&target), Some(0.002));
        assert_eq!(rig.clipped_gap(&mesh(&[0.004])), None);
    }
}
