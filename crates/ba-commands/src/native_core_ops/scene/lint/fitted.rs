//! Names only nominate candidates. Require a rigid binding and bound the
//! entire evaluated detail, including faces missed by the depth sampler.
use super::mesh::{Authored, Local, Mesh};
use super::pose::skeleton;
use ba_data_abi::blend::{Blend, Value, scene::Object};
use glam::{DMat4, DQuat, DVec3};
use std::{collections::HashMap, ops::Range, sync::OnceLock};

const PARENT_OBJECT: i64 = 0;
const PARENT_BONE: i64 = 7;
const DEFORM_GROUPS: i64 = 1;
const DEFORM_ENVELOPES: i64 = 2;

/// What a part is fixed to: a bone of an armature object, or a mesh object.
#[derive(PartialEq)]
enum Anchor {
    Bone(u64, String),
    Object(u64),
}

pub(super) struct Part {
    anchor: Option<Anchor>,
    head: Option<Box<Head>>,
}

struct Head {
    id: u64,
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

fn head_bone(file: &Blend<'_>, rig: Value<'_>, bone: &str) -> Option<Anchor> {
    let known = skeleton(file, rig)?.bone(bone).is_some();
    (known && matches!(token(&bone.to_ascii_lowercase()), "head" | "skull"))
        .then(|| Anchor::Bone(rig.old(), bone.to_owned()))
}

fn parent(file: &Blend<'_>, object: Value<'_>) -> Option<Anchor> {
    let mut child = object;
    for _ in 0..32 {
        if child.list("constraints").next().is_some() {
            return None;
        }
        let parent = child.follow("parent")?;
        let kind = file.object(parent.old())?.kind;
        match child.int("partype") & 15 {
            PARENT_BONE => return head_bone(file, parent, child.string("parsubstr")),
            PARENT_OBJECT if kind == "EMPTY" => child = parent,
            PARENT_OBJECT if kind == "MESH" => return Some(Anchor::Object(parent.old())),
            _ => return None,
        }
    }
    None
}

// The largest eigenvector of a symmetric matrix, by Jacobi rotations.
fn dominant(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [[0.; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.;
    }
    for _ in 0..64 {
        let off: f64 = (0..4)
            .flat_map(|p| (p + 1..4).map(move |q| (p, q)))
            .map(|(p, q)| a[p][q] * a[p][q])
            .sum();
        let diagonal: f64 = (0..4).map(|i| a[i][i] * a[i][i]).sum();
        if off <= 1e-30 * diagonal || !off.is_finite() {
            break;
        }
        for p in 0..3 {
            for q in p + 1..4 {
                if a[p][q] == 0. {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2. * a[p][q]);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.));
                let c = 1. / t.hypot(1.);
                let s = t * c;
                for row in a.iter_mut().chain(v.iter_mut()) {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                let (x, y) = (a[p], a[q]);
                for k in 0..4 {
                    a[p][k] = c * x[k] - s * y[k];
                    a[q][k] = s * x[k] + c * y[k];
                }
            }
        }
    }
    let best = (0..4)
        .max_by(|&i, &j| a[i][i].total_cmp(&a[j][j]))
        .unwrap_or(0);
    v.map(|row| row[best])
}

// The rotation, single scale and translation that best take one point set
// to another, in closed form over the centred points. Unlike a basis of
// four points it needs no volume: a card or a strip has a pose too, and
// never a mirrored one.
fn similarity(rest: &[DVec3], posed: &[DVec3]) -> Option<(glam::DMat3, DVec3)> {
    let count = rest.len() as f64;
    let from = rest.iter().sum::<DVec3>() / count;
    let to = posed.iter().sum::<DVec3>() / count;
    let mut s = [[0.; 3]; 3];
    let (mut spread, mut moved) = (0., 0.);
    for (p, q) in rest.iter().zip(posed) {
        let (p, q) = (*p - from, *q - to);
        for (i, row) in s.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell += p[i] * q[j];
            }
        }
        spread += p.length_squared();
        moved += q.length_squared();
    }
    if spread <= 0. || !spread.is_finite() || !moved.is_finite() {
        return None;
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    let [w, x, y, z] = dominant([
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, yy - xx - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, zz - xx - yy],
    ]);
    let turn = DQuat::from_xyzw(x, y, z, w);
    if !turn.is_finite() || turn.length_squared() == 0. {
        return None;
    }
    let linear = glam::DMat3::from_quat(turn.normalize()) * (moved / spread).sqrt();
    Some((linear, to - linear * from))
}

// The map that takes the rest vertices to the evaluated ones, when a single
// one does: the pose a rigid skin gives its whole mesh. Read off the
// evaluated mesh, so it holds whatever poses the bone. Any affine map for
// vertices that span space; a turn with one scale for those that lie in a
// plane or on a line, where nothing tells more.
fn rigid_pose(rest: &[[f32; 3]], posed: &[[f64; 3]]) -> Option<DMat4> {
    if rest.is_empty() || rest.len() != posed.len() {
        return None;
    }
    let at = |i: usize| DVec3::from(rest[i].map(f64::from));
    let moved = |i: usize| DVec3::from(posed[i]);
    let origin = at(0);
    // Four rest vertices that span space: the farthest from the first, from
    // the line through those two and from the plane through those three.
    let farthest = |score: &dyn Fn(DVec3) -> f64| {
        (0..rest.len())
            .map(|i| (score(at(i) - origin), i))
            .filter(|(score, _)| score.is_finite())
            .max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let (extent, i) = farthest(&|d| d.length_squared())?;
    let x = at(i) - origin;
    let (_, j) = farthest(&|d| d.cross(x).length_squared())?;
    let y = at(j) - origin;
    let normal = x.cross(y);
    let (_, k) = farthest(&|d| d.dot(normal).abs())?;
    let z = at(k) - origin;
    let basis = glam::DMat3::from_cols(x, y, z);
    let extent = extent.sqrt();
    let (linear, translation) = if basis.determinant().abs() > 1e-9 * extent.powi(3) {
        let linear = glam::DMat3::from_cols(
            moved(i) - moved(0),
            moved(j) - moved(0),
            moved(k) - moved(0),
        ) * basis.inverse();
        (linear, moved(0) - linear * origin)
    } else {
        let rest: Vec<_> = (0..rest.len()).map(at).collect();
        let posed: Vec<_> = (0..posed.len()).map(moved).collect();
        similarity(&rest, &posed)?
    };
    let reach = (0..rest.len())
        .map(|v| (moved(v) - moved(0)).length())
        .fold(extent, f64::max);
    let tolerance = 1e-4 * reach;
    (0..rest.len())
        .all(|v| (linear * at(v) + translation - moved(v)).length() <= tolerance)
        .then(|| DMat4::from_mat3_translation(linear, translation))
}
// The pose a single unmasked, fully weighted group gives the whole mesh, in
// the mesh's own space.
fn skin(
    file: &Blend<'_>,
    object: &Object,
    authored: &Authored,
    local: &Local<'_>,
    rigid: &mut HashMap<u64, bool>,
) -> Option<(Anchor, DMat4)> {
    let modifier = object.modifiers.first()?;
    let raw = file.get(modifier.old)?;
    let record = file.get(object.old)?;
    let flags = raw.int("deformflag");
    let [bone] = authored.mesh.vertex_groups.as_slice() else {
        return None;
    };
    if !modifier.show_viewport
        || !modifier.show_render
        || flags & DEFORM_GROUPS == 0
        || flags & DEFORM_ENVELOPES != 0
        || !raw.string("defgrp_name").is_empty()
        || (object.parent.is_some() && record.int("partype") & 15 != PARENT_OBJECT)
    {
        return None;
    }
    let rig = raw.follow("object")?;
    let binding = head_bone(file, rig, bone)?;
    let bones = skeleton(file, rig)?;
    let posed = bones.bone(bone)?;
    if !posed.deform || bones.rest_position {
        return None;
    }
    // Only the original, single unmasked group is invariant across seeks.
    let weights = &authored.mesh.weights;
    let n = authored.mesh.positions.len();
    if n == 0
        || n > 4_000_000
        || !*rigid.entry(object.old).or_insert_with(|| {
            weights.len() == n
                && weights.iter().all(|row| {
                    row.iter()
                        .any(|&(group, weight)| group == 0 && weight == 1.)
                })
        })
    {
        return None;
    }
    let pose = rigid_pose(&authored.mesh.positions, &local.surface.local_positions)?;
    Some((binding, pose))
}

impl Part {
    pub(super) fn read(
        file: &Blend<'_>,
        object: &Object,
        world: DMat4,
        local: &Local<'_>,
        authored: Option<&Authored>,
        rigid: &mut HashMap<u64, bool>,
    ) -> Option<Self> {
        let role = role(&object.name)?;
        let record = file.get(object.old)?;
        let authored = authored?;
        if record.list("constraints").next().is_some() || record.ptr("rigidbody_object") != 0 {
            return None;
        }
        let mods = &object.modifiers;
        let mut cage = None;
        let mut transform = world;
        let skinned = mods.len() == 1 && mods[0].kind == "ARMATURE";
        let anchor = if skinned {
            if authored.shape_keys {
                return None;
            }
            let (anchor, pose) = skin(file, object, authored, local, rigid)?;
            transform *= pose;
            Some(anchor)
        } else {
            if mods.is_empty() {
                if authored.shape_keys && !local.unchanged_shape(authored) {
                    return None;
                }
            } else {
                // A node-generated overlay may coexist with a rigid head,
                // but never trust a deformed, simulated or replaced cage.
                if role == Role::Detail || mods.iter().any(|m| m.kind != "NODES") {
                    return None;
                }
                cage = Some(local.preserved_cage(authored)?);
            }
            parent(file, record)
        };
        let head = (role == Role::Head).then(|| {
            let normal = glam::DMat3::from_mat4(transform).inverse().transpose();
            Box::new(Head {
                id: object.old,
                skinned,
                cage,
                axes: DVec3::AXES.map(|a| (normal * a).normalize()),
                shell: OnceLock::new(),
            })
        });
        Some(Self { head, anchor })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rigid_pose_is_read_off_the_moved_vertices() {
        let rest: Vec<[f32; 3]> = (0..27)
            .map(|i| {
                [
                    (i % 3) as f32,
                    (i / 3 % 3) as f32 * 0.5,
                    (i / 9) as f32 * 2.,
                ]
            })
            .collect();
        let pose = DMat4::from_rotation_translation(
            glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.4, -1.1, 2.3),
            DVec3::new(3., -2., 0.5),
        ) * DMat4::from_scale(DVec3::new(1., 1.5, 0.75));
        let apply = |p: &[f32; 3]| pose.transform_point3(DVec3::from(p.map(f64::from)));
        let posed: Vec<[f64; 3]> = rest.iter().map(|p| apply(p).to_array()).collect();
        let found = rigid_pose(&rest, &posed).expect("one map");
        assert!(found.abs_diff_eq(pose, 1e-9), "{found:?}");

        // One vertex out of place: the mesh did not move as a whole.
        let mut bent = posed.clone();
        bent[13][2] += 0.01;
        assert!(rigid_pose(&rest, &bent).is_none());
        // A collapsed mesh does not fix a pose.
        assert!(rigid_pose(&[[0.; 3]; 5], &[[0.; 3]; 5]).is_none());
        assert!(rigid_pose(&[[f32::NAN; 3]; 5], &[[0.; 3]; 5]).is_none());
        assert!(rigid_pose(&rest, &posed[1..]).is_none());
        assert!(rigid_pose(&[], &[]).is_none());
    }

    #[test]
    fn only_anatomy_names_take_a_role() {
        assert!(role("Head") == Some(Role::Head) && role("hero_Skull.001") == Some(Role::Head));
        assert!(role("Hair_L") == Some(Role::Detail) && role("Eyelashes") == Some(Role::Detail));
        assert!(role("Helmet_Head").is_none() && role("Glass_Eye").is_none());
        assert!(role("Body").is_none() && role("").is_none());
    }

    #[test]
    fn a_flat_or_straight_part_still_has_a_rigid_pose() {
        let pose = DMat4::from_rotation_translation(
            glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.7, 0.3, -1.9),
            DVec3::new(0.5, 4., -2.),
        ) * DMat4::from_scale(DVec3::splat(1.25));
        let apply = |rest: &[[f32; 3]], pose: DMat4| -> Vec<[f64; 3]> {
            rest.iter()
                .map(|p| {
                    pose.transform_point3(DVec3::from(p.map(f64::from)))
                        .to_array()
                })
                .collect()
        };
        // A tilted card, a strip of collinear points and a single edge.
        let card: Vec<[f32; 3]> = vec![
            [-0.3, -0.3, 0.98],
            [0.3, -0.3, 0.98],
            [0.3, 0.3, 1.05],
            [-0.3, 0.3, 1.05],
        ];
        let strip: Vec<[f32; 3]> = (0..5).map(|i| [i as f32, 2. * i as f32, 1.]).collect();
        for rest in [&card, &strip, &strip[..2].to_vec()] {
            let posed = apply(rest, pose);
            let found = rigid_pose(rest, &posed).expect("a pose");
            for (p, q) in rest.iter().zip(&posed) {
                let moved = found.transform_point3(DVec3::from(p.map(f64::from)));
                assert!(moved.distance(DVec3::from(*q)) < 1e-9, "{rest:?}");
            }
            // A rotation with one scale, never a mirror.
            assert!(found.determinant() > 0.);
        }
        // What a card does not say about itself is not made up: unmoved, it has no pose.
        let unmoved: Vec<[f64; 3]> = card.iter().map(|p| p.map(f64::from)).collect();
        assert!(
            rigid_pose(&card, &unmoved)
                .unwrap()
                .abs_diff_eq(DMat4::IDENTITY, 1e-9)
        );
        assert!(
            rigid_pose(&card, &apply(&card, pose))
                .unwrap()
                .abs_diff_eq(pose, 1e-9)
        );
        // A card that bends or is sheared did not move as a whole.
        let mut bent = apply(&card, pose);
        bent[2][1] += 0.01;
        assert!(rigid_pose(&card, &bent).is_none());
        let sheared: Vec<[f64; 3]> = card
            .iter()
            .map(|p| {
                [
                    f64::from(p[0]) + 0.5 * f64::from(p[1]),
                    f64::from(p[1]),
                    f64::from(p[2]),
                ]
            })
            .collect();
        assert!(rigid_pose(&card, &sheared).is_none());
        // Turned over, a card is still the same card.
        let flipped: Vec<[f64; 3]> = card
            .iter()
            .map(|p| [-f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
            .collect();
        assert!(rigid_pose(&card, &flipped).is_some_and(|pose| pose.determinant() > 0.));
        // Points that all coincide fix no pose.
        assert!(rigid_pose(&[[1.; 3]; 4], &[[2.; 3]; 4]).is_none());
    }
}
