//! A fitted part is still a measured crossing. Names only nominate candidates;
//! require a common rigid head attachment and bound the *entire* part against
//! the evaluated head, including triangles missed by the depth sampling stride.
use super::Mesh;
use crate::handlers::asset::rna::R;
use blender_sys::BlenderEngine;
use glam::DVec3;
use std::sync::OnceLock;

#[derive(PartialEq)]
pub(super) enum Anchor {
    Bone(i32, String),
    Object(i32),
}

pub(super) enum Part {
    Head {
        id: i32,
        anchor: Option<Anchor>,
        axes: [DVec3; 3],
        shell: OnceLock<Shell>,
    },
    Detail(Anchor),
}

fn token(name: &str) -> String {
    name.rsplit(|c: char| !c.is_alphanumeric())
        .find(|s| {
            !s.is_empty()
                && !s.bytes().all(|b| b.is_ascii_digit())
                && !matches!(*s, "L" | "R" | "left" | "right")
        })
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn head_bone(rig: R, bone: String, deform: bool) -> Result<Option<Anchor>, String> {
    if rig.string("type")? != "ARMATURE" || !matches!(token(&bone).as_str(), "head" | "skull") {
        return Ok(None);
    }
    let Some(b) = rig.ptr("data")?.ptr("bones")?.named(&bone)? else {
        return Ok(None);
    };
    if deform && !b.boolean("use_deform")? {
        return Ok(None);
    }
    Ok(Some(Anchor::Bone(rig.int("session_uid")?, bone)))
}

// An empty between the detail and bone is common. Never climb through a
// different bone or an intervening mesh to find a convenient shared ancestor.
fn anchor(engine: &BlenderEngine, ob: R, name: &str) -> Result<Option<Anchor>, String> {
    let mods = ob.ptr("modifiers")?.items()?;
    for &m in &mods {
        if m.string("type")? != "ARMATURE" {
            continue;
        }
        // Only rigid skinning. A mixed head/torso mesh, envelopes, a mask or
        // a topology-changing stack cannot certify every evaluated vertex.
        let groups = ob.ptr("vertex_groups")?;
        if mods.len() != 1
            || groups.len()? != 1
            || !m.boolean("show_viewport")?
            || !m.boolean("show_render")?
            || !m.boolean("use_vertex_groups")?
            || m.boolean("use_bone_envelopes")?
            || !m.string("vertex_group")?.is_empty()
        {
            return Ok(None);
        }
        let bone = groups.items()?[0].string("name")?;
        let Some(rig) = m.opt("object")? else {
            return Ok(None);
        };
        let Some(binding) = head_bone(rig, bone.clone(), true)? else {
            return Ok(None);
        };
        let n = ob.ptr("data")?.ptr("vertices")?.len()?;
        if n == 0 || n > 4_000_000 {
            return Ok(None);
        }
        let weights = engine
            .vertex_group_weights(name, &bone, n)
            .map_err(|e| e.to_string())?;
        return Ok(weights.iter().all(|&w| w == 1.).then_some(binding));
    }
    let mut child = ob;
    for _ in 0..32 {
        let Some(parent) = child.opt("parent")? else {
            return Ok(None);
        };
        match child.string("parent_type")?.as_str() {
            "BONE" => return head_bone(parent, child.string("parent_bone")?, false),
            "OBJECT" if parent.string("type")? == "EMPTY" => child = parent,
            "OBJECT" if parent.string("type")? == "MESH" => {
                return Ok(Some(Anchor::Object(parent.int("session_uid")?)));
            }
            _ => return Ok(None),
        }
    }
    Ok(None)
}

impl Part {
    pub(super) fn read(
        engine: &BlenderEngine,
        ob: R,
        name: &str,
        world: glam::Mat4,
    ) -> Result<Option<Self>, String> {
        let part = match token(name).as_str() {
            "head" | "skull" | "face" => {
                let anchor = anchor(engine, ob, name)?;
                if anchor.is_none() && ob.ptr("modifiers")?.len()? != 0 {
                    return Ok(None);
                }
                let normal = glam::DMat3::from_mat4(world.as_dmat4())
                    .inverse()
                    .transpose();
                Self::Head {
                    id: ob.int("session_uid")?,
                    anchor,
                    axes: DVec3::AXES.map(|a| (normal * a).normalize()),
                    shell: OnceLock::new(),
                }
            }
            "hair" | "coiffure" | "curls" | "scalp" | "scalpcap" | "beard" | "moustache"
            | "mustache" | "brow" | "brows" | "eyebrow" | "eyebrows" | "lash" | "lashes"
            | "eyelash" | "eyelashes" | "eye" | "eyeball" => {
                let Some(binding) = anchor(engine, ob, name)? else {
                    return Ok(None);
                };
                Self::Detail(binding)
            }
            _ => return Ok(None),
        };
        Ok(Some(part))
    }
}

pub(super) struct Shell {
    planes: Vec<(DVec3, f64)>,
    width: f64,
}

impl Shell {
    fn new(head: &Mesh, axes: [DVec3; 3]) -> Self {
        // Supporting planes in object axes and bevel directions. Fewer
        // directions can only reject a fit, never admit a deeper crossing.
        let mut planes = Vec::new();
        let mut width = f64::INFINITY;
        for (i, axis) in axes.into_iter().enumerate() {
            let mut add = |dir: DVec3| {
                let (lo, hi) =
                    head.points
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                            let x = p.dot(dir);
                            (lo.min(x), hi.max(x))
                        });
                width = width.min(hi - lo);
                planes.extend([(dir, hi), (-dir, -lo)]);
            };
            add(axis);
            for (j, other) in axes.into_iter().enumerate() {
                if i != j {
                    add((axis + 0.25 * other).normalize());
                    add((axis - 0.25 * other).normalize());
                }
            }
        }
        Self { planes, width }
    }

    fn seated(&self, part: &Mesh, depth: f64) -> bool {
        // Two independent limits relative to the narrowest head dimension:
        // measured penetration <= 2%, worst-case shell <= 4%. Require actual
        // protrusion as well, so an embedded detail cannot pass as seated.
        if !(depth > 0. && depth <= self.width * 0.02 && self.width.is_finite()) {
            return false;
        }
        let mut outside = false;
        for face in part.faces.iter() {
            let tri = face.map(|v| part.points[v]);
            // All three vertices must pass the SAME plane. By convexity this
            // also bounds the interior of long triangles piercing the skull.
            if !self.planes.iter().any(|&(dir, limit)| {
                let d = tri.map(|p| p.dot(dir) - limit);
                outside |= d.iter().any(|&x| x > 0.);
                d.iter().all(|&x| x >= -self.width * 0.04)
            }) {
                return false;
            }
        }
        outside
    }
}

pub(super) fn seated(a: &Mesh, b: &Mesh, depth: f64) -> bool {
    let (head, detail) = if matches!(a.part, Some(Part::Head { .. })) {
        (a, b)
    } else {
        (b, a)
    };
    let (
        Some(Part::Head {
            id,
            anchor,
            axes,
            shell,
        }),
        Some(Part::Detail(binding)),
    ) = (&head.part, &detail.part)
    else {
        return false;
    };
    let attached = match binding {
        Anchor::Object(parent) => parent == id,
        Anchor::Bone(..) => anchor.as_ref() == Some(binding),
    };
    attached
        && axes.iter().all(|v| v.is_finite())
        && shell
            .get_or_init(|| Shell::new(head, *axes))
            .seated(detail, depth)
}

pub(super) fn direct_pair(a: &Mesh, b: &Mesh) -> bool {
    matches!((&a.part, &b.part),
        (Some(Part::Head {id,..}),Some(Part::Detail(Anchor::Object(parent))))
        | (Some(Part::Detail(Anchor::Object(parent))),Some(Part::Head {id,..})) if parent==id)
}
