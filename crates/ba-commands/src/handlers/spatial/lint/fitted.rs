//! Names only nominate candidates. Require a rigid binding and bound the
//! entire evaluated detail, including faces missed by the depth sampler.
use super::{Mesh, mesh::Local};
use crate::handlers::asset::rna::R;
use blender_sys::BlenderEngine;
use glam::{DMat4, DVec3};
use std::{ops::Range, sync::OnceLock};

#[derive(PartialEq)]
enum Anchor {
    Bone(i32, String),
    Object(i32),
}

pub(super) struct Part {
    anchor: Option<Anchor>,
    head: Option<Box<Head>>,
}

struct Head {
    id: i32,
    skinned: bool,
    cage: Option<Range<usize>>,
    axes: [DVec3; 3],
    shell: OnceLock<Shell>,
}

#[derive(PartialEq)]
enum Role {
    Head,
    Detail,
}

fn token(name: &str) -> &str {
    name.rsplit(|c: char| !c.is_alphanumeric())
        .find(|s| {
            !s.is_empty()
                && !s.bytes().all(|b| b.is_ascii_digit())
                && !matches!(*s, "l" | "r" | "left" | "right")
        })
        .unwrap_or_default()
}

fn role(name: &str) -> Option<Role> {
    let lower = name.to_ascii_lowercase();
    let role = match token(&lower) {
        "head" | "skull" | "face" => Role::Head,
        "hair" | "coiffure" | "curls" | "scalp" | "scalpcap" | "beard" | "moustache"
        | "mustache" | "brow" | "brows" | "eyebrow" | "eyebrows" | "lash" | "lashes"
        | "eyelash" | "eyelashes" | "eye" | "eyeball" => Role::Detail,
        _ => return None,
    };
    // A compound like Glass_Eye or Helmet_Head is not an anatomical role.
    let prop = lower.split(|c: char| !c.is_alphanumeric()).any(|s| {
        matches!(
            s,
            "glass"
                | "glasses"
                | "goggle"
                | "goggles"
                | "visor"
                | "mask"
                | "helmet"
                | "hat"
                | "hood"
                | "cap"
                | "collar"
                | "strap"
                | "band"
                | "pin"
                | "clip"
                | "ring"
                | "patch"
                | "cloth"
                | "armor"
                | "coat"
                | "shirt"
                | "prop"
                | "stamp"
                | "pillar"
                | "wall"
        )
    });
    (!prop).then_some(role)
}

// Test eligibility independently of binding quality. A broken binding
// must not restore the ancestor skip for a deeply penetrating child.
pub(super) fn direct_pair(a: &Mesh, b: &Mesh) -> bool {
    matches!(
        (role(&a.name), role(&b.name)),
        (Some(Role::Head), Some(Role::Detail)) | (Some(Role::Detail), Some(Role::Head))
    )
}

fn head_bone(rig: R, bone: String) -> Result<Option<Anchor>, String> {
    if rig.string("type")? != "ARMATURE"
        || !matches!(token(&bone.to_ascii_lowercase()), "head" | "skull")
        || rig.ptr("data")?.ptr("bones")?.named(&bone)?.is_none()
    {
        return Ok(None);
    }
    Ok(Some(Anchor::Bone(
        rig.ptr("original")?.int("session_uid")?,
        bone,
    )))
}

fn parent(ob: R) -> Result<Option<Anchor>, String> {
    let mut child = ob;
    for _ in 0..32 {
        if child.ptr("constraints")?.len()? != 0 {
            return Ok(None);
        }
        let Some(parent) = child.opt("parent")? else {
            return Ok(None);
        };
        match child.string("parent_type")?.as_str() {
            "BONE" => return head_bone(parent, child.string("parent_bone")?),
            "OBJECT" if parent.string("type")? == "EMPTY" => child = parent,
            "OBJECT" if parent.string("type")? == "MESH" => {
                return Ok(Some(Anchor::Object(
                    parent.ptr("original")?.int("session_uid")?,
                )));
            }
            _ => return Ok(None),
        }
    }
    Ok(None)
}

fn skin(
    engine: &BlenderEngine,
    ob: R,
    name: &str,
    m: R,
    rigid: &OnceLock<bool>,
) -> Result<Option<(Anchor, DMat4)>, String> {
    let groups = ob.ptr("vertex_groups")?;
    if groups.len()? != 1
        || !m.boolean("show_viewport")?
        || !m.boolean("show_render")?
        || !m.boolean("use_vertex_groups")?
        || m.boolean("use_bone_envelopes")?
        || !m.string("vertex_group")?.is_empty()
        || ob
            .opt("parent")?
            .is_some_and(|_| ob.string("parent_type").as_deref() != Ok("OBJECT"))
    {
        return Ok(None);
    }
    let bone = groups.items()?[0].string("name")?;
    let Some(rig) = m.opt("object")? else {
        return Ok(None);
    };
    let Some(binding) = head_bone(rig, bone.clone())? else {
        return Ok(None);
    };
    let Some(pb) = rig.ptr("pose")?.ptr("bones")?.named(&bone)? else {
        return Ok(None);
    };
    let rest = pb.ptr("bone")?;
    if !rest.boolean("use_deform")? || rig.ptr("data")?.string("pose_position")? != "POSE" {
        return Ok(None);
    }
    // Only the original, single unmasked group is invariant across seeks.
    let n = ob.ptr("data")?.ptr("vertices")?.len()?;
    if n == 0
        || n > 4_000_000
        || !*rigid.get_or_init(|| {
            engine
                .vertex_group_weights(name, &bone, n)
                .is_ok_and(|w| w.iter().all(|&v| v == 1.))
        })
    {
        return Ok(None);
    }
    let world = rig.matrix("matrix_world")?.as_dmat4();
    let pose = world
        * pb.matrix("matrix")?.as_dmat4()
        * rest.matrix("matrix_local")?.as_dmat4().inverse()
        * world.inverse();
    Ok(Some((binding, pose)))
}

impl Part {
    pub(super) fn read(
        engine: &BlenderEngine,
        original: R,
        ob: R,
        name: &str,
        world: glam::Mat4,
        local: &Local,
        rigid: &OnceLock<bool>,
    ) -> Result<Option<Self>, String> {
        let Some(role) = role(name) else {
            return Ok(None);
        };
        if ob.ptr("constraints")?.len()? != 0 || ob.opt("rigid_body")?.is_some() {
            return Ok(None);
        }
        let mods = ob.ptr("modifiers")?.items()?;
        let mut cage = None;
        let mut transform = world.as_dmat4();
        let skinned = mods.len() == 1 && mods[0].string("type")? == "ARMATURE";
        let anchor = if skinned {
            if original.ptr("data")?.opt("shape_keys")?.is_some() {
                return Ok(None);
            }
            let Some((anchor, pose)) = skin(engine, original, name, mods[0], rigid)? else {
                return Ok(None);
            };
            transform = pose * transform;
            Some(anchor)
        } else {
            if mods.is_empty() {
                if original.ptr("data")?.opt("shape_keys")?.is_some()
                    && !local.unchanged_shape(original)?
                {
                    return Ok(None);
                }
            } else {
                // A node-generated overlay may coexist with a rigid head,
                // but never trust a deformed, simulated or replaced cage.
                if role == Role::Detail
                    || mods
                        .iter()
                        .any(|m| m.string("type").as_deref() != Ok("NODES"))
                {
                    return Ok(None);
                }
                let Some(base) = local.preserved_cage(original)? else {
                    return Ok(None);
                };
                cage = Some(base);
            }
            parent(ob)?
        };
        let id = original.int("session_uid")?;
        let head = (role == Role::Head).then(|| {
            let normal = glam::DMat3::from_mat4(transform).inverse().transpose();
            Box::new(Head {
                id,
                skinned,
                cage,
                axes: DVec3::AXES.map(|a| (normal * a).normalize()),
                shell: OnceLock::new(),
            })
        });
        Ok(Some(Self { head, anchor }))
    }
}

struct Shell {
    planes: Vec<(DVec3, f64)>,
    width: f64,
}

impl Shell {
    fn new(head: &Mesh, axes: [DVec3; 3], cage: Option<Range<usize>>) -> Self {
        // Sample the faces of a cube in the posed basis, including oblique
        // directions for rounded skulls. A missing direction can only reject
        // a fit, never certify a deeper triangle.
        let mut planes = Vec::with_capacity(122);
        let mut width = f64::INFINITY;
        for (i, axis) in axes.into_iter().enumerate() {
            for (j, other) in axes.iter().enumerate() {
                if i != j {
                    for s in [-0.25, 0.25] {
                        let dir = (axis + *other * s).normalize();
                        planes.extend([
                            (dir, head.surface().support(dir)),
                            (-dir, head.surface().support(-dir)),
                        ]);
                    }
                }
            }
            for j in -2i32..=2 {
                for k in -2i32..=2 {
                    let b = (i + 1) % 3;
                    let c = (i + 2) % 3;
                    if (b < i && j.abs() == 2) || (c < i && k.abs() == 2) {
                        continue;
                    }
                    let dir =
                        (axis * 2. + axes[b] * f64::from(j) + axes[c] * f64::from(k)).normalize();
                    let high = head.surface().support(dir);
                    let low = head.surface().support(-dir);
                    planes.extend([(dir, high), (-dir, low)]);
                    width = width.min(high + low);
                }
            }
        }
        if let Some(range) = cage {
            // Appended geometry cannot inflate the allowed depth or extend
            // the head to a remote socket. Check against the unchanged cage.
            let points = &head.points[range];
            for axis in axes {
                let (lo, hi) = points
                    .iter()
                    .map(|p| p.dot(axis))
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
                        (a.min(x), b.max(x))
                    });
                width = width.min(hi - lo);
                if head.surface().support(axis) > hi + 0.06 * (hi - lo)
                    || head.surface().support(-axis) > -lo + 0.06 * (hi - lo)
                {
                    width = 0.;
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
        for face in part.faces.iter() {
            let tri = face.map(|v| part.points[v]);
            // All three vertices must pass the SAME plane. By convexity this
            // also bounds the interior of long triangles piercing the skull.
            if !self.planes.iter().any(|&(dir, limit)| {
                let d = tri.map(|p| p.dot(dir) - limit);
                d.iter().all(|&x| x >= -self.width * 0.04)
            }) {
                return false;
            }
        }
        self.planes
            .iter()
            .any(|&(dir, limit)| part.surface().support(dir) > limit)
    }
}

pub(super) fn seated(a: &Mesh, b: &Mesh, depth: f64) -> bool {
    let (host, detail) = if a.part.as_ref().is_some_and(|p| p.head.is_some()) {
        (a, b)
    } else {
        (b, a)
    };
    let (
        Some(Part {
            head: Some(head),
            anchor,
        }),
        Some(Part {
            head: None,
            anchor: Some(binding),
        }),
    ) = (&host.part, &detail.part)
    else {
        return false;
    };
    let attached = match binding {
        Anchor::Object(parent) => !head.skinned && *parent == head.id,
        Anchor::Bone(..) => anchor.as_ref() == Some(binding),
    };
    if !attached
        || !head.axes.iter().all(|v| v.is_finite())
        || (head.cage.is_none() && !host.surface().closed)
    {
        return false;
    }
    head.shell
        .get_or_init(|| Shell::new(host, head.axes, head.cage.clone()))
        .seated(detail, depth)
}
