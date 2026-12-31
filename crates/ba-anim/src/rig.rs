//! Bridge from owned SDNA snapshots to the streams consumed by skinning.
//! Parsing, group remapping and rest inverses happen once at bind time.
mod external;
pub mod matrix;
use crate::{
    action::{self, Values},
    armature::Transform,
    binding,
    driver::Drivers,
    pose::{ObjectSpace, PosePlan},
    shape,
};
use anyhow::{Context, Result, ensure};
use ba_blend::{
    Blend, Value,
    mesh::Mesh,
    rig::{Action, AnimData, anim_data},
    shape::{ShapeKeys, shape_keys},
};
use glam::{Mat4, Quat, Vec3};
use std::collections::{HashMap, HashSet};

// BHead addresses are only unique within one file. Intern each resolved
// (file, address) pair into a compact rig-local ID during binding.
#[derive(Default)]
struct Scope {
    ids: HashMap<(usize, u64), u64>,
    actions: Vec<Action>,
    stacks: crate::fmodifier::Stacks,
    curves: HashSet<u64>,
}
impl Scope {
    fn id(&mut self, v: Value<'_>) -> u64 {
        let next = self.ids.len() as u64 + 1;
        *self
            .ids
            .entry((std::ptr::from_ref(v.file()) as usize, v.old()))
            .or_insert(next)
    }
    fn animation<'a>(
        &mut self,
        owner: Value<'a>,
        resolve: &impl Fn(Value<'a>) -> Result<Value<'a>>,
    ) -> Result<Option<AnimData>> {
        let Some(mut data) = anim_data(owner) else {
            return Ok(None);
        };
        for pointer in std::iter::once(&mut data.action).chain(
            data.tracks
                .iter_mut()
                .flat_map(|t| &mut t.strips)
                .map(|s| &mut s.action),
        ) {
            if *pointer == 0 {
                continue;
            }
            let source = resolve(
                owner
                    .file()
                    .get(*pointer)
                    .context("missing animation source")?,
            )?;
            *pointer = self.id(source);
            if self.actions.iter().all(|a| a.old != *pointer) {
                let mut action = ba_blend::rig::action(source).context("expected linked action")?;
                action.old = *pointer;
                // F-Curve addresses key the stacks and are only unique in
                // one file. Linked actions must not share one.
                for curve in action.all_fcurves() {
                    let stack = crate::fmodifier::modifier_stack(source.file(), curve);
                    let fresh = self.curves.insert(curve.old);
                    ensure!(
                        fresh || stack.is_none() && !self.stacks.contains_key(&curve.old),
                        "ambiguous F-Modifier owner"
                    );
                    if let Some(stack) = stack {
                        self.stacks.insert(curve.old, stack);
                    }
                }
                self.actions.push(action);
            }
        }
        Ok(Some(data))
    }
}

struct Object {
    id: u64,
    parent: u64,
    parent_inverse: Mat4,
    base: Transform,
    delta: Transform,
    animation: Option<AnimData>,
    drivers: Option<Drivers>,
    drivers_failed: bool,
}

fn transform(v: Value<'_>, delta: bool) -> Transform {
    let field = |s, d| if delta { d } else { s };
    let [w, x, y, z] = v.floats(field("quat", "dquat"));
    let scale = if delta {
        "dscale"
    } else if v.field("scale").is_some() {
        "scale"
    } else {
        "size"
    };
    Transform {
        location: v.floats::<3>(field("loc", "dloc")).into(),
        rotation_mode: v.int("rotmode") as i32,
        rotation_euler: v.floats::<3>(field("rot", "drot")).into(),
        rotation_quaternion: Quat::from_xyzw(x, y, z, w),
        axis: v.floats::<3>(field("rotAxis", "drotAxis")).into(),
        angle: v.float(field("rotAngle", "drotAngle")),
        scale: v.floats::<3>(scale).into(),
    }
}

impl Object {
    fn local(&self, values: &Values) -> Result<Mat4> {
        let mut t = binding::object_transform(values, self.base)?;
        t.location += self.delta.location;
        t.scale *= self.delta.scale;
        let delta = Transform {
            location: Vec3::ZERO,
            scale: Vec3::ONE,
            ..self.delta
        }
        .matrix()?;
        let m = t.matrix()?;
        Ok(Mat4 {
            w_axis: m.w_axis,
            ..delta * m
        })
    }
}

/// Immutable deformation streams in mesh coordinates.
pub struct Skin {
    pub name: String,
    pub basis: Vec<Vec3>,
    pub deltas: Vec<Vec<Vec3>>,
    pub indices: Vec<u32>,
    pub face_offsets: Vec<u32>,
    pub weights: Vec<Vec<(u32, f32)>>,
    pub dual_quaternion: bool,
    pub mask: Option<crate::armature::ArmatureMask>,
    /// Mesh-to-armature transform at bind time, set for segmented rigs.
    bind: Mat4,
    object: u64,
    keys: Option<ShapeKeys>,
    animation: Option<AnimData>,
}

fn indices(src: &[i32]) -> Result<Vec<u32>> {
    src.iter()
        .map(|&x| u32::try_from(x).context("negative mesh index"))
        .collect()
}

/// Legacy files store the vertex group names on the Object (`Object.defbase`);
/// Blender migrates them onto the Mesh when reading.
fn group_names<'a>(object: Value<'a>, mesh: &Mesh) -> Vec<String> {
    if !mesh.vertex_groups.is_empty() {
        return mesh.vertex_groups.clone();
    }
    object
        .list("defbase")
        .map(|group| group.string("name").to_owned())
        .collect()
}

fn scalar<const N: usize>(bytes: &[u8], at: usize) -> Result<[u8; N]> {
    let end = at.checked_add(N).context("mesh weight offset overflow")?;
    bytes
        .get(at..end)
        .context("truncated vertex weights")?
        .try_into()
        .map_err(|_| anyhow::anyhow!("truncated vertex weights"))
}

/// Vertex weights of a legacy mesh whose dvert pointer sits in the Mesh
/// block instead of a CustomData layer.
fn legacy_weights(data: Value<'_>, count: usize) -> Result<Vec<Vec<(u32, f32)>>> {
    let Some(bytes) = data.data("dvert") else {
        return Ok(vec![Vec::new(); count]);
    };
    let header = data.header();
    let endian = header.endian;
    let pointer = header.pointer_size;
    let stride = pointer.checked_add(8).context("mesh weight stride")?;
    let need = count.checked_mul(stride).context("mesh weight size")?;
    ensure!(bytes.len() >= need, "truncated vertex weights");
    let read_pointer = |at: usize| -> Result<u64> {
        match pointer {
            4 => Ok(u64::from(endian.u32(scalar::<4>(bytes, at)?))),
            8 => Ok(endian.u64(scalar::<8>(bytes, at)?)),
            _ => anyhow::bail!("invalid pointer size"),
        }
    };
    let mut weights = Vec::with_capacity(count);
    for vertex in 0..count {
        let base = vertex.checked_mul(stride).context("mesh weight offset")?;
        let dw = read_pointer(base)?;
        let totweight = endian.u32(scalar::<4>(bytes, base + pointer)?) as i32;
        ensure!(totweight >= 0, "negative vertex weight count");
        let totweight = usize::try_from(totweight).context("vertex weight count")?;
        if totweight == 0 {
            weights.push(Vec::new());
            continue;
        }
        ensure!(dw != 0, "missing vertex weights");
        let block = data.block(dw).context("missing vertex weights block")?;
        let payload = data.file().payload(block);
        let need = totweight.checked_mul(8).context("vertex weight size")?;
        ensure!(payload.len() >= need, "truncated vertex weights");
        let mut entries = Vec::with_capacity(totweight);
        for index in 0..totweight {
            let at = index.checked_mul(8).context("vertex weight offset")?;
            let group = endian.u32(scalar::<4>(payload, at)?);
            let weight = endian.f32(scalar::<4>(payload, at + 4)?);
            entries.push((group, weight));
        }
        weights.push(entries);
    }
    Ok(weights)
}

/// Resolve per-vertex group weights to the deforming bones of `pose`.
fn bone_weights(
    pose: &PosePlan,
    groups: &[String],
    source: &[Vec<(u32, f32)>],
    count: usize,
) -> Result<Vec<Vec<(u32, f32)>>> {
    let map: Vec<_> = groups
        .iter()
        .map(|g| {
            pose.names()
                .get(g)
                .copied()
                .filter(|&i| pose.armature().bones[i].flag & (1 << 12) == 0)
        })
        .collect();
    let mut weights = Vec::with_capacity(count);
    for vertex in source {
        let mut mapped = Vec::with_capacity(vertex.len());
        for &(group, w) in vertex {
            ensure!(w.is_finite() && w >= 0.0, "invalid vertex weight");
            if let Some(i) = mapped_weight(&map, group) {
                mapped.push((i as u32, w));
            }
        }
        // BKE armature_deform skips negligible contributions rather than
        // amplifying a near-zero influence to full weight.
        let sum = mapped.iter().map(|pair| pair.1).sum::<f32>();
        ensure!(sum.is_finite(), "vertex weight sum overflow");
        if sum <= 1e-4 {
            mapped.clear();
        }
        weights.push(mapped);
    }
    weights.resize_with(count, Vec::new);
    Ok(weights)
}

fn mapped_weight(map: &[Option<usize>], group: u32) -> Option<usize> {
    // Blender's armature deform ignores MDeformWeight entries whose group
    // index is outside the target's group range.
    map.get(group as usize).copied().flatten()
}

fn same_channel(a: &Transform, b: &Transform) -> bool {
    let near = |x: f32, y: f32| (x - y).abs() <= 1e-4 * y.abs().max(1.0);
    let near3 = |u: glam::Vec3, v: glam::Vec3| near(u.x, v.x) && near(u.y, v.y) && near(u.z, v.z);
    let near4 = |u: glam::Quat, v: glam::Quat| {
        let (ua, va) = (u.to_array(), v.to_array());
        (0..4).all(|i| near(ua[i], va[i]))
    };
    a.rotation_mode == b.rotation_mode
        && near3(a.location, b.location)
        && near3(a.rotation_euler, b.rotation_euler)
        && near4(a.rotation_quaternion, b.rotation_quaternion)
        && near3(a.axis, b.axis)
        && near(a.angle, b.angle)
        && near3(a.scale, b.scale)
}

impl Skin {
    fn read<'a>(
        object: Value<'a>,
        scope: &mut Scope,
        armature: u64,
        pose: &PosePlan,
        resolve: &impl Fn(Value<'a>) -> Result<Value<'a>>,
    ) -> Result<Self> {
        let mut modifier = None;
        for m in object
            .list("modifiers")
            .filter(|m| m.ty() == "ArmatureModifierData")
        {
            if let Some(target) = m.follow("object")
                && scope.id(resolve(target)?) == armature
            {
                modifier = Some(m);
                break;
            }
        }
        let modifier = modifier.context("no matching armature modifier")?;
        let flags = modifier.int("deformflag");
        ensure!(flags & 1 != 0, "armature requires vertex groups");
        let data = resolve(object.follow("data").context("missing skinned mesh")?)?;
        let mesh = data.file().mesh(data.old())?;
        let mask = crate::armature::modifier_mask(
            &mesh,
            modifier.string("defgrp_name"),
            flags & i64::from(crate::armature::ARM_DEF_INVERT_VGROUP) != 0,
        )?;
        let groups = group_names(object, &mesh);
        let source = if mesh.weights.len() == mesh.positions.len() && !mesh.weights.is_empty() {
            mesh.weights.clone()
        } else if mesh.positions.is_empty() {
            Vec::new()
        } else {
            legacy_weights(data, mesh.positions.len())?
        };
        let weights = bone_weights(pose, &groups, &source, mesh.positions.len())?;
        let (mut keys, animation) = if data.ptr("key") != 0 {
            let key = resolve(data.follow("key").context("missing linked shape key")?)?;
            (shape_keys(key)?, scope.animation(key, resolve)?)
        } else {
            (None, None)
        };
        let (basis, deltas) = if let Some(k) = &mut keys {
            let s = shape::prepare(k, &mesh)?;
            // Per-frame sampling needs only the interpolation metadata.
            for block in &mut k.blocks {
                block.positions = Vec::new()
            }
            (s.basis, s.deltas)
        } else {
            (
                mesh.positions
                    .iter()
                    .copied()
                    .map(Vec3::from_array)
                    .collect(),
                Vec::new(),
            )
        };
        Ok(Self {
            name: object.id_name().to_owned(),
            object: scope.id(object),
            indices: indices(&mesh.corner_verts)?,
            face_offsets: if mesh.face_offsets.is_empty() && mesh.corner_verts.is_empty() {
                vec![0]
            } else {
                indices(&mesh.face_offsets)?
            },
            basis,
            deltas,
            weights,
            keys,
            animation,
            dual_quaternion: flags & 4 != 0,
            mask,
            bind: Mat4::IDENTITY,
        })
    }

    fn coefficients(
        &self,
        actions: &[Action],
        stacks: &crate::fmodifier::Stacks,
        frame: f32,
    ) -> Result<Vec<f32>> {
        let Some(keys) = &self.keys else {
            return Ok(Vec::new());
        };
        let mut weights: Vec<_> = keys.blocks.iter().map(|k| k.value).collect();
        let mut time = keys.time;
        if let Some(data) = &self.animation {
            let values = action::evaluate_with(data, actions, frame, &Values::new(), stacks)?;
            binding::apply_shapes(&values, keys, &mut weights, &mut time)?;
        }
        shape::coefficients(keys, &weights, time)
    }
}

/// Proxy object IDs for vertex group targets, apart from scope IDs (counting up from 1) and
/// external bone proxies (counting down from u64::MAX).
const VERTEX_TARGET_BASE: u64 = 1 << 62;

struct PendingVertexTarget<'a> {
    proxy: u64,
    object: Value<'a>,
    group: String,
}

/// A constraint target on a vertex group of a mesh this armature deforms (HumGen aims the jaw
/// at a lip vertex of its own body). Blender's `contarget_get_mesh_mat` takes the weighted
/// centre of the group on the evaluated mesh, in world space.
struct VertexTarget {
    proxy: u64,
    skin: Skin,
    vertices: Vec<(usize, f32)>,
}

impl VertexTarget {
    fn read<'a>(
        pending: PendingVertexTarget<'a>,
        scope: &mut Scope,
        armature: u64,
        pose: &PosePlan,
        resolve: &impl Fn(Value<'a>) -> Result<Value<'a>>,
    ) -> Result<Self> {
        let skin = Skin::read(pending.object, scope, armature, pose, resolve)
            .context("unsupported vertex group target mesh")?;
        ensure!(
            skin.mask.is_none(),
            "unsupported vertex group target deform"
        );
        let data = resolve(
            pending
                .object
                .follow("data")
                .context("missing target mesh")?,
        )?;
        let mesh = data.file().mesh(data.old())?;
        let group = group_names(pending.object, &mesh)
            .iter()
            .position(|g| *g == pending.group)
            .context("missing target vertex group")?;
        let group = u32::try_from(group).context("target vertex group index")?;
        let source = if mesh.weights.len() == mesh.positions.len() && !mesh.weights.is_empty() {
            mesh.weights.clone()
        } else {
            legacy_weights(data, mesh.positions.len())?
        };
        let vertices: Vec<_> = source
            .iter()
            .enumerate()
            .filter_map(|(v, entries)| {
                entries
                    .iter()
                    .find(|&&(g, w)| g == group && w > 0.0)
                    .map(|&(_, w)| (v, w))
            })
            .collect();
        ensure!(!vertices.is_empty(), "empty target vertex group");
        Ok(Self {
            proxy: pending.proxy,
            skin,
            vertices,
        })
    }

    /// The group's weighted centre in world space, deformed by `palette` (armature-space
    /// deform matrices), or at rest without one.
    fn place(
        &self,
        objects: &HashMap<u64, ObjectSpace>,
        world: Mat4,
        palette: Option<(&[Mat4], &[Mat4])>,
        actions: &[Action],
        stacks: &crate::fmodifier::Stacks,
        frame: f32,
    ) -> Result<ObjectSpace> {
        let mesh = objects
            .get(&self.skin.object)
            .context("missing target mesh object")?
            .world;
        let to_armature = world.inverse() * mesh;
        let coefficients = self.skin.coefficients(actions, stacks, frame)?;
        let (mut sum, mut total) = (Vec3::ZERO, 0.0f32);
        for &(v, w) in &self.vertices {
            let mut p = *self
                .skin
                .basis
                .get(v)
                .context("target vertex out of range")?;
            for (k, &c) in coefficients.iter().enumerate() {
                if let Some(d) = self.skin.deltas.get(k).and_then(|d| d.get(v)) {
                    p += *d * c;
                }
            }
            let q = to_armature.transform_point3(p);
            let deformed = match palette {
                Some((palette, rest)) => {
                    let weights = self.skin.weights.get(v).map_or(&[][..], Vec::as_slice);
                    skin_point(q, weights, palette, rest, self.skin.dual_quaternion)?
                }
                None => q,
            };
            sum += world.transform_point3(deformed) * w;
            total += w;
        }
        let at = Mat4::from_translation(sum / total);
        ensure!(at.is_finite(), "invalid vertex group target");
        Ok(ObjectSpace {
            world: at,
            local: at,
        })
    }
}

/// One armature-space point skinned like the GPU deform program (`deform.wgsl`): linear blend,
/// or dual quaternions with Blender's split of scale in the posed bone's basis.
fn skin_point(
    p: Vec3,
    weights: &[(u32, f32)],
    palette: &[Mat4],
    rest: &[Mat4],
    dual_quaternion: bool,
) -> Result<Vec3> {
    let contrib: f32 = weights.iter().map(|&(_, w)| w).sum();
    if weights.is_empty() || contrib <= 1e-4 {
        return Ok(p);
    }
    let mut lbs = Vec3::ZERO;
    let (mut real, mut dual) = (glam::Vec4::ZERO, glam::Vec4::ZERO);
    for &(bone, w) in weights {
        let m = palette
            .get(bone as usize)
            .context("target bone out of range")?;
        let affine = m.transform_point3(p);
        lbs += affine * w;
        if dual_quaternion {
            let base = rest.get(bone as usize).copied().unwrap_or(Mat4::IDENTITY);
            let posed = *m * base;
            let y = posed.y_axis.truncate().normalize_or_zero();
            let z = posed.x_axis.truncate().cross(y).normalize_or_zero();
            let x = y.cross(z);
            let rigid = glam::Mat3::from_cols(x, y, z) * glam::Mat3::from_mat4(base.inverse());
            let mut q = glam::Vec4::from(Quat::from_mat3(&orthonormal(rigid)).normalize());
            if q.w < 0.0 {
                q = -q;
            }
            let rotated = Quat::from_vec4(q) * p;
            let t = affine - rotated;
            let d = glam::Vec4::from(
                Quat::from_xyzw(0.5 * t.x, 0.5 * t.y, 0.5 * t.z, 0.0) * Quat::from_vec4(q),
            );
            let w = if real.dot(q) < 0.0 { -w } else { w };
            real += q * w;
            dual += d * w;
        }
    }
    if !dual_quaternion {
        return Ok(lbs);
    }
    let len2 = real.dot(real);
    if len2 <= 1e-12 {
        return Ok(lbs);
    }
    let inv = len2.sqrt().recip();
    let r = real * inv;
    let d = (dual - real * (real.dot(dual) / len2)) * inv;
    let t = Quat::from_vec4(d) * Quat::from_vec4(r).conjugate();
    Ok(Quat::from_vec4(r) * p + 2.0 * glam::Vec3::new(t.x, t.y, t.z))
}

/// Gram-Schmidt in x, y, z order, as `quat_from_mat` in the GPU armature code.
fn orthonormal(m: glam::Mat3) -> glam::Mat3 {
    let x = m.x_axis.normalize_or_zero();
    let y = (m.y_axis - x * x.dot(m.y_axis)).normalize_or_zero();
    let mut z = (m.z_axis - x * x.dot(m.z_axis) - y * y.dot(m.z_axis)).normalize_or_zero();
    if x.cross(y).dot(z) < 0.0 {
        z = -z;
    }
    glam::Mat3::from_cols(x, y, z)
}

pub struct Rig {
    external: external::Sources,
    vertex_targets: Vec<VertexTarget>,
    id: u64,
    pose: PosePlan,
    objects: Vec<Object>,
    drivers: Option<Drivers>,
    actions: Vec<Action>,
    stacks: crate::fmodifier::Stacks,
    dense: Option<crate::dense::DensePose>,
    segments: crate::bendy::Segments,
    skins: Vec<Skin>,
    /// Scene frame the file was saved at, when the file has a scene.
    saved_frame: Option<f32>,
    drivers_failed: bool,
}

pub struct SkinFrame {
    /// Bone deformations are blended in armature space, as in Blender,
    /// before transforming the result back to mesh space.
    pub to_armature: Mat4,
    pub to_mesh: Mat4,
    pub palette: Vec<Mat4>,
    pub coefficients: Vec<f32>,
}
pub struct Frame {
    pub world: Mat4,
    /// Matrices indexed like `Rig::pose().armature().bones`, in armature space.
    pub bones: Vec<Mat4>,
    pub skins: Vec<SkinFrame>,
}

impl Rig {
    /// Bind the named armature and skinned objects. Object parents and constraint
    /// targets are included transitively. No source bytes are retained.
    pub fn read(file: &Blend<'_>, name: &str, meshes: &[&str]) -> Result<Self> {
        Self::read_resolved(file, name, meshes, Ok)
    }

    /// Resolve a root object's file and follow its data links. `files` must be
    /// indexed by the graph's `FileId`s. A local override owns the pose and
    /// animation; its linked armature can live in a different library.
    pub fn read_linked(
        graph: &ba_blend::linked::LinkedGraph,
        files: &[Blend<'_>],
        name: &str,
        meshes: &[&str],
    ) -> Result<Self> {
        let original = graph
            .find_id_by_name(0, "OB", name)
            .and_then(|id| id.original.as_ref())
            .context("unresolved rig object")?;
        let source = files.get(original.file).context("missing rig library")?;
        let object = source.get(original.old).context("missing rig ID")?;
        ensure!(
            object.ty() == "Object" && object.id_name() == name,
            "rig library mismatch"
        );
        // Look only in the selected rig's hierarchy; a sibling shot
        // override must never silently retarget its bones or action.
        let root = graph
            .id(original.file, original.old)
            .and_then(|id| id.override_library.as_ref())
            .map(|o| o.hierarchy_root.pointer);
        let mut overrides = HashMap::new();
        for local in graph.local_overrides(original.file) {
            let Some(over) = local.override_library.as_ref() else {
                continue;
            };
            // None is a plain local rig. Some(0) is a legacy rootless
            // override. Neither is a wildcard for sibling hierarchies.
            if root != Some(over.hierarchy_root.pointer) {
                continue;
            }
            if let Some(reference) = &over.reference.original {
                let key = (reference.file, reference.old);
                overrides
                    .entry(key)
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(local.old));
            }
        }
        Self::read_resolved(source, name, meshes, |value| {
            let file = files
                .iter()
                .position(|f| std::ptr::eq(f, value.file()))
                .context("unknown source library")?;
            let (from, old) = if value.ty() == "ID" {
                let loc = graph
                    .id(file, value.old())
                    .and_then(|id| id.original.as_ref())
                    .context("unresolved rig data link")?;
                (loc.file, loc.old)
            } else {
                (file, value.old())
            };
            if let Some(&candidate) = overrides.get(&(from, old)) {
                let local = candidate.context("ambiguous linked rig override")?;
                return source
                    .get(local)
                    .filter(|v| v.ty() != "ID")
                    .context("missing local override");
            }
            let target = files
                .get(from)
                .and_then(|f| f.get(old))
                .context("missing linked data")?;
            ensure!(target.id_name() == value.id_name(), "linked data mismatch");
            Ok(target)
        })
    }
    /// Bind local overrides to linked armature, mesh and action datablocks.
    /// Resolve `ID` placeholders to their source values; preserve full local
    /// objects (including local override channels and parenting).
    pub fn read_resolved<'a>(
        file: &'a Blend<'a>,
        name: &str,
        meshes: &[&str],
        resolve: impl Fn(Value<'a>) -> Result<Value<'a>>,
    ) -> Result<Self> {
        Self::bind_resolved(file, name, meshes, &resolve, true)
    }

    fn bind_resolved<'a>(
        file: &'a Blend<'a>,
        name: &str,
        meshes: &[&str],
        resolve: &impl Fn(Value<'a>) -> Result<Value<'a>>,
        allow_external: bool,
    ) -> Result<Self> {
        let lookup = |name: &str| {
            let raw = file
                .ids("OB")
                .filter(|o| o.id_name() == name)
                // A local override shadows its same-named linked reference.
                .min_by_key(|o| o.ptr("id.lib") != 0)
                .or_else(|| {
                    file.linked_ids()
                        .find(|id| id.code == "OB" && id.name == name)
                        .and_then(|id| file.get(id.old))
                })
                .with_context(|| format!("missing object {name}"))?;
            resolve(raw)
        };
        let mut scope = Scope::default();
        let owner = lookup(name)?;
        let id = scope.id(owner);
        let data = resolve(owner.follow("data").context("missing armature ID")?)?;
        let armature = data
            .file()
            .armatures()
            .find(|a| a.old == data.old())
            .context("missing armature data")?;
        let source = ba_blend::pose::pose(owner)?.context("missing pose")?;
        let saved = crate::pose_order::Saved::read(owner, &source, |old| {
            owner
                .file()
                .get(old)
                .and_then(|v| resolve(v).ok())
                .is_some_and(|v| std::ptr::eq(v.file(), owner.file()) && v.old() == owner.old())
        })
        .ok();
        let bound = (|| -> Result<(PosePlan, external::Sources, Vec<Value<'a>>, Vec<PendingVertexTarget<'a>>)> {
            let mut source = source.clone();
            let decoded = crate::constraints::transform_constraint::decode_pose(owner, &source)?;
            let mut transforms = Vec::with_capacity(decoded.len());
            for (channel, row) in source.channels.iter_mut().zip(decoded) {
                let mut out_row = Vec::with_capacity(row.len());
                for (c, item) in channel.constraints.iter_mut().zip(row) {
                    if let Some(item) = item {
                        c.target = item.target;
                        c.subtarget = item.subtarget;
                        out_row.push(Some(item.transform));
                    } else {
                        out_row.push(None);
                    }
                }
                transforms.push(out_row);
            }
            let decoded = crate::constraints::stretch_to::decode_pose(owner, &source)?;
            let mut stretches = Vec::with_capacity(decoded.len());
            for (channel, row) in source.channels.iter_mut().zip(decoded) {
                let row = channel
                    .constraints
                    .iter_mut()
                    .zip(row)
                    .map(|(constraint, item)| {
                        let item = item?;
                        constraint.target = item.target;
                        constraint.subtarget = item.subtarget;
                        Some(item.stretch)
                    })
                    .collect();
                stretches.push(row);
            }
            let mut constraint_actions = Vec::new();
            let decoded = crate::constraints::rig_constraints::decode_pose(
                owner,
                &source,
                resolve,
                &mut constraint_actions,
            )?;
            let mut extras = Vec::with_capacity(decoded.len());
            for (channel, row) in source.channels.iter_mut().zip(decoded) {
                let row = channel
                    .constraints
                    .iter_mut()
                    .zip(row)
                    .map(|(constraint, item)| {
                        let item = item?;
                        constraint.target = item.target;
                        constraint.subtarget = item.subtarget;
                        Some(item.data)
                    })
                    .collect();
                extras.push(row);
            }
            let mut required = vec![owner];
            let mut external = external::Sources::default();
            let mut vertex_targets = Vec::new();
            for channel in &mut source.channels {
                for c in &mut channel.constraints {
                    if c.flags & ((1 << 2) | (1 << 9)) != 0 {
                        continue;
                    }
                    if c.target != 0 && !c.subtarget.is_empty() && allow_external {
                        let obj =
                            resolve(owner.file().get(c.target).context("missing target ID")?)?;
                        let target = scope.id(obj);
                        if target != id && obj.ty() == "Object" && obj.int("type") == 1 {
                            // A vertex group of a mesh: Blender aims at the weighted centre of
                            // the group on the target's evaluated (deformed) mesh.
                            ensure!(
                                matches!(
                                    c.kind,
                                    ba_blend::pose::DAMPED_TRACK | ba_blend::pose::TRACK_TO | ba_blend::pose::COPY_LOCATION
                                ) && c.target_space == 0,
                                "unsupported vertex group target"
                            );
                            let proxy = VERTEX_TARGET_BASE + vertex_targets.len() as u64;
                            vertex_targets.push(PendingVertexTarget {
                                proxy,
                                object: obj,
                                group: std::mem::take(&mut c.subtarget),
                            });
                            c.target = proxy;
                            c.head_tail = 0.;
                            required.push(obj);
                            continue;
                        }
                        if target != id {
                            c.target = target;
                            external.bind(obj, c, resolve)?;
                            continue;
                        }
                    }
                    for target in [&mut c.target, &mut c.pole_target] {
                        if *target == 0 {
                            continue;
                        }
                        let obj = resolve(owner.file().get(*target).context("missing target ID")?)?;
                        *target = scope.id(obj);
                        required.push(obj);
                    }
                }
            }
            let pose = PosePlan::new_with_decoded(
                armature.clone(),
                id,
                &source,
                &transforms,
                &stretches,
                Some((extras, constraint_actions)),
                saved.as_ref(),
            )?;
            Ok((pose, external, required, vertex_targets))
        })();
        let (pose, external, mut required, pending_targets) = match bound {
            Ok(bound) => bound,
            Err(error) => {
                let saved = saved.as_ref().ok_or_else(|| anyhow::anyhow!("{error:#}"))?;
                (
                    PosePlan::from_saved(armature, &source, saved)
                        .with_context(|| format!("{error:#}"))?,
                    external::Sources::default(),
                    vec![owner],
                    Vec::new(),
                )
            }
        };
        let mut skins = Vec::new();
        for &mesh in meshes {
            let obj = lookup(mesh)?;
            required.push(obj);
            skins.push(
                Skin::read(obj, &mut scope, id, &pose, resolve)
                    .with_context(|| format!("binding {mesh}"))?,
            );
        }
        let mut vertex_targets = Vec::with_capacity(pending_targets.len());
        for pending in pending_targets {
            vertex_targets.push(
                VertexTarget::read(pending, &mut scope, id, &pose, resolve)
                    .context("binding vertex group target")?,
            );
        }
        let mut objects = Vec::new();
        let mut done = HashSet::new();
        for required_object in required {
            let mut current = Some(required_object);
            let mut path = Vec::new();
            while let Some(v) = current {
                let object_id = scope.id(v);
                if done.contains(&object_id) {
                    break;
                }
                ensure!(v.ty() == "Object", "expected object parent or target");
                ensure!(
                    path.iter().all(|o: &Object| o.id != object_id),
                    "cyclic object parenting"
                );
                current = if v.ptr("parent") == 0 {
                    None
                } else {
                    Some(resolve(v.follow("parent").context("missing parent")?)?)
                };
                let mut drivers_failed = false;
                let drivers = if object_id == id {
                    None
                } else {
                    match Drivers::read(v) {
                        Ok(drivers) => Some(drivers),
                        Err(_) => {
                            drivers_failed = true;
                            None
                        }
                    }
                };
                path.push(Object {
                    id: object_id,
                    parent: current.map_or(0, |parent| scope.id(parent)),
                    parent_inverse: Mat4::from_cols_array(&v.floats("parentinv")),
                    base: transform(v, false),
                    delta: transform(v, true),
                    animation: scope.animation(v, resolve)?,
                    drivers,
                    drivers_failed,
                });
            }
            for obj in path.into_iter().rev() {
                done.insert(obj.id);
                objects.push(obj);
            }
        }
        let actions = scope.actions;
        let stacks = scope.stacks;
        let (drivers, owner_drivers_failed) = match Drivers::read(owner) {
            Ok(drivers) => (Some(drivers), false),
            Err(_) if pose.saved_only() => (None, true),
            Err(error) => return Err(error),
        };
        // Dense sampling reads keys directly: it knows no value modifiers
        // and skips the channels its drivers have to compare.
        let dense = objects
            .iter()
            .find(|o| o.id == id && stacks.is_empty())
            .and_then(|o| o.animation.as_ref())
            .filter(|_| drivers.as_ref().is_none_or(|d| !d.reads_animation()))
            .and_then(|data| crate::dense::DensePose::bind(data, &actions, &pose));
        let segments = crate::bendy::Segments::new(pose.armature(), data, owner)?;
        if segments.enabled() {
            let mut world = HashMap::<u64, Mat4>::new();
            for obj in &objects {
                let local = obj.local(&Values::new())?;
                let w = if obj.parent == 0 {
                    local
                } else {
                    *world.get(&obj.parent).context("missing bind parent")?
                        * obj.parent_inverse
                        * local
                };
                world.insert(obj.id, w);
            }
            let rig = world.get(&id).context("missing armature bind transform")?;
            ensure!(
                rig.determinant().abs() > 1e-20,
                "singular armature bind transform"
            );
            for skin in &mut skins {
                let mesh = world
                    .get(&skin.object)
                    .context("missing skin bind transform")?;
                skin.bind = rig.inverse() * *mesh;
                segments.split(pose.armature(), skin.bind, &skin.basis, &mut skin.weights);
            }
        }
        let saved_frame = file
            .ids("GLOB")
            .next()
            .and_then(|v| v.follow("curscene"))
            .filter(|v| v.ty() == "Scene")
            .or_else(|| file.ids("SC").next())
            .map(|scene| scene.int("r.cfra") as i32 as f32 + scene.float("r.subframe"));
        let drivers_failed =
            owner_drivers_failed || objects.iter().any(|object| object.drivers_failed);
        Ok(Self {
            external,
            vertex_targets,
            id,
            pose,
            objects,
            skins,
            segments,
            actions,
            stacks,
            dense,
            drivers,
            saved_frame,
            drivers_failed,
        })
    }
    /// Whether a driver of the armature or an object it reaches could not
    /// be read.
    pub fn drivers_unsupported(&self) -> bool {
        self.drivers_failed
    }
    pub fn pose(&self) -> &PosePlan {
        &self.pose
    }
    /// Palette order includes deformation rings for segmented bones.
    pub fn palette_rest(&self) -> &[Mat4] {
        self.segments.rest()
    }
    pub fn skins(&self) -> &[Skin] {
        &self.skins
    }
    /// Palette weights for vertices that are not the bound mesh of skin
    /// `index` but are deformed like it: groups resolve to deforming bones
    /// and segmented bones split at `positions`, as the skin's own weights.
    pub fn bind_weights(
        &self,
        index: usize,
        groups: &[String],
        weights: &[Vec<(u32, f32)>],
        positions: &[Vec3],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let skin = self.skins.get(index).context("missing skin")?;
        ensure!(weights.len() <= positions.len(), "vertex weight count");
        let mut out = bone_weights(&self.pose, groups, weights, positions.len())?;
        if self.segments.enabled() {
            self.segments
                .split(self.pose.armature(), skin.bind, positions, &mut out);
        }
        Ok(out)
    }
    pub fn evaluate(&self, frame: f32) -> Result<Frame> {
        self.evaluate_pose(frame, &[])
    }

    /// Local quaternion overrides are applied after action sampling and before constraints.
    pub fn evaluate_pose(&self, frame: f32, rotations: &[(usize, Quat)]) -> Result<Frame> {
        ensure!(frame.is_finite(), "invalid frame");
        let mut objects = HashMap::<u64, ObjectSpace>::with_capacity(self.objects.len());
        let mut rig_values = Values::new();
        let mut channels = self.pose.channels().to_vec();
        for obj in &self.objects {
            let mut values = if obj.id == self.id
                && self
                    .dense
                    .as_ref()
                    .is_some_and(|d| d.sample(frame, &mut channels))
            {
                Values::new()
            } else if let Some(data) = &obj.animation {
                action::evaluate_with(data, &self.actions, frame, &Values::new(), &self.stacks)?
            } else {
                Values::new()
            };
            if obj.id == self.id {
                // Dense actions have already sampled into channels. Sparse
                // actions must be bound before reading any transform driver.
                if let Some(drivers) = &self.drivers {
                    if drivers.needs_pose() {
                        binding::apply_pose(&values, self.pose.names(), &mut channels)?;
                    }
                    drivers.evaluate_with_pose(
                        frame,
                        &mut values,
                        Some((&self.pose, &channels)),
                    )?;
                    binding::apply_pose(&values, self.pose.names(), &mut channels)?;
                }
            } else if let Some(drivers) = &obj.drivers {
                drivers.evaluate(frame, &mut values)?;
            }
            let local = obj.local(&values)?;
            if obj.id == self.id {
                rig_values = values;
            }
            let world = if obj.parent == 0 {
                local
            } else {
                let parent = objects.get(&obj.parent).context("missing parent")?.world;
                matrix::mul_m4_m4m4(matrix::mul_m4_m4m4(parent, obj.parent_inverse), local)
            };
            ensure!(world.is_finite(), "invalid object transform");
            // Blender defines LOCAL for an unparented object relative to
            // its own rotated axes, with scale retained.
            let local = if obj.parent == 0 {
                let axes = glam::Mat3::from_cols(
                    local.x_axis.truncate().normalize_or_zero(),
                    local.y_axis.truncate().normalize_or_zero(),
                    local.z_axis.truncate().normalize_or_zero(),
                );
                if axes.determinant().abs() > 1e-20 {
                    Mat4::from_mat3(axes.inverse()) * world
                } else {
                    local
                }
            } else {
                local
            };
            objects.insert(obj.id, ObjectSpace { world, local });
        }
        if !rotations.is_empty() {
            binding::apply_pose(&rig_values, self.pose.names(), &mut channels)?;
            for &(i,q) in rotations {
                let channel = channels.get_mut(i).context("unknown bone")?;
                ensure!(q.is_normalized(), "invalid bone rotation");
                channel.rotation_mode = 0;
                channel.rotation_quaternion = q;
            }
        }
        self.external.sample(frame, &mut objects)?;
        let world = objects.get(&self.id).context("missing rig")?.world;
        if !self.vertex_targets.is_empty() {
            // A first pass with each target at rest, then aim at the group as that pass
            // deformed it. Exact whenever the group does not follow the constrained bone, as in
            // Blender, whose depsgraph evaluates the mesh before the constraint reads it.
            for target in &self.vertex_targets {
                let space =
                    target.place(&objects, world, None, &self.actions, &self.stacks, frame)?;
                objects.insert(target.proxy, space);
            }
            let bones = self
                .pose
                .evaluate(&channels, world, &objects, &rig_values)?;
            let palette = self
                .segments
                .matrices(self.pose.armature(), &bones, &rig_values)?;
            for target in &self.vertex_targets {
                let space = target.place(
                    &objects,
                    world,
                    Some((&palette, self.segments.rest())),
                    &self.actions,
                    &self.stacks,
                    frame,
                )?;
                objects.insert(target.proxy, space);
            }
        }
        // A saved pose matrix is the pose at the saved frame as long as no
        // channel moved away from the authored value since it was stored.
        let saved_ready = self.saved_frame == Some(frame)
            && self.pose.channels().len() == channels.len()
            && channels
                .iter()
                .zip(self.pose.channels())
                .all(|(now, stored)| same_channel(now, stored));
        let bones = if self.pose.armature().flag & 1 != 0 {
            self.pose
                .armature()
                .bones
                .iter()
                .map(|bone| Mat4::from_cols_array_2d(&bone.rest))
                .collect()
        } else if self.pose.saved_only() {
            ensure!(saved_ready, "saved pose is stale");
            self.pose
                .saved_matrices()
                .context("missing saved pose")?
                .to_vec()
        } else {
            match self.pose.evaluate(&channels, world, &objects, &rig_values) {
                Ok(bones) => bones,
                Err(error) => match self.pose.saved_matrices() {
                    Some(saved) if saved_ready => saved.to_vec(),
                    _ => return Err(error),
                },
            }
        };
        let deform = self
            .segments
            .matrices(self.pose.armature(), &bones, &rig_values)?;
        let mut skins = Vec::with_capacity(self.skins.len());
        for skin in &self.skins {
            let mesh = objects.get(&skin.object).context("missing skin")?.world;
            ensure!(mesh.determinant().abs() > 1e-20, "singular mesh transform");
            // BKE armature_deform inverts the armature-to-target product.
            let spaces = matrix::invert_m4_m4(mesh)
                .map(|inverse| matrix::mul_m4_m4m4(inverse, world))
                .and_then(|post| Some((matrix::invert_m4_m4(post)?, post)));
            let (pre, post) =
                spaces.unwrap_or_else(|| (world.inverse() * mesh, mesh.inverse() * world));
            skins.push(SkinFrame {
                to_armature: pre,
                to_mesh: post,
                palette: deform.clone(),
                coefficients: skin.coefficients(&self.actions, &self.stacks, frame)?,
            });
        }
        Ok(Frame {
            world,
            bones,
            skins,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_range_vertex_groups_are_ignored() {
        let map = [Some(2), None, Some(0)];
        assert_eq!(mapped_weight(&map, 0), Some(2));
        assert_eq!(mapped_weight(&map, 1), None);
        assert_eq!(mapped_weight(&map, 2), Some(0));
        assert_eq!(mapped_weight(&map, 3), None);
        assert_eq!(mapped_weight(&map, u32::MAX), None);
    }

    #[test]
    fn vertex_target_skinning_matches_a_rigid_bone() -> Result<()> {
        let rest =
            Mat4::from_rotation_translation(Quat::from_rotation_z(0.4), Vec3::new(0.1, 0.2, 1.5));
        let posed = Mat4::from_rotation_translation(
            Quat::from_rotation_x(0.7) * Quat::from_rotation_z(0.4),
            Vec3::new(0.3, -0.2, 1.4),
        );
        let palette = [posed * rest.inverse()];
        let p = Vec3::new(0.05, -0.1, 1.62);
        let expected = palette[0].transform_point3(p);
        for dual_quaternion in [false, true] {
            let got = skin_point(p, &[(0, 1.0)], &palette, &[rest], dual_quaternion)?;
            assert!(
                got.abs_diff_eq(expected, 1e-5),
                "{dual_quaternion}: {got} vs {expected}"
            );
            let unweighted = skin_point(p, &[], &palette, &[rest], dual_quaternion)?;
            assert_eq!(unweighted, p);
        }
        Ok(())
    }
}
