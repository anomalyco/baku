//! Bridge from owned SDNA snapshots to the streams consumed by skinning.
//! Parsing, group remapping and rest inverses happen once at bind time.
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
    rig::{Action, AnimData, anim_data},
    shape::{ShapeKeys, shape_keys},
};
use glam::{Mat4, Quat, Vec3};
use std::collections::{HashMap, HashSet};

struct Object {
    id: u64,
    parent: u64,
    parent_inverse: Mat4,
    base: Transform,
    delta: Transform,
    animation: Option<AnimData>,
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
    object: u64,
    keys: Option<ShapeKeys>,
    animation: Option<AnimData>,
}

fn indices(src: &[i32]) -> Result<Vec<u32>> {
    src.iter()
        .map(|&x| u32::try_from(x).context("negative mesh index"))
        .collect()
}

impl Skin {
    fn read<'a>(
        object: Value<'a>,
        armature: u64,
        pose: &PosePlan,
        resolve: &impl Fn(Value<'a>) -> Result<Value<'a>>,
    ) -> Result<Self> {
        let modifier = object
            .list("modifiers")
            .find(|m| m.ty() == "ArmatureModifierData" && m.ptr("object") == armature)
            .context("no matching armature modifier")?;
        let flags = modifier.int("deformflag");
        ensure!(flags & 1 != 0, "armature requires vertex groups");
        ensure!(
            modifier.string("defgrp_name").is_empty(),
            "modifier group masks not supported"
        );
        let data = resolve(object.follow("data").context("missing skinned mesh")?)?;
        let mesh = data.file().mesh(data.old())?;
        let map: Vec<_> = mesh
            .vertex_groups
            .iter()
            .map(|g| {
                pose.names()
                    .get(g)
                    .copied()
                    .filter(|&i| pose.armature().bones[i].flag & (1 << 12) == 0)
            })
            .collect();
        let mut weights = Vec::with_capacity(mesh.positions.len());
        for vertex in &mesh.weights {
            let mut mapped = Vec::with_capacity(vertex.len());
            for &(group, w) in vertex {
                ensure!(w.is_finite() && w >= 0.0, "invalid vertex weight");
                if let Some(&i) = map
                    .get(group as usize)
                    .context("invalid vertex group index")?
                    .as_ref()
                {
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
        weights.resize_with(mesh.positions.len(), Vec::new);
        let mut keys = shape_keys(data)?;
        let animation = data.follow("key").and_then(anim_data);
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
            object: object.old(),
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
        })
    }

    fn coefficients(&self, actions: &[Action], frame: f32) -> Result<Vec<f32>> {
        let Some(keys) = &self.keys else {
            return Ok(Vec::new());
        };
        let mut weights: Vec<_> = keys.blocks.iter().map(|k| k.value).collect();
        let mut time = keys.time;
        if let Some(data) = &self.animation {
            let values = action::evaluate(data, actions, frame, &Values::new())?;
            binding::apply_shapes(&values, keys, &mut weights, &mut time)?;
        }
        shape::coefficients(keys, &weights, time)
    }
}

pub struct Rig {
    id: u64,
    pose: PosePlan,
    objects: Vec<Object>,
    drivers: Drivers,
    actions: Vec<Action>,
    dense: Option<crate::dense::DensePose>,
    segments: crate::bendy::Segments,
    skins: Vec<Skin>,
}

pub struct SkinFrame {
    /// LBS uses mesh-space matrices. Dual quaternions must be blended in
    /// armature space before transforming the result back to mesh space.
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
        Self::read_resolved(source, name, meshes, |value| {
            if value.ty() != "ID" {
                return Ok(value);
            }
            let loc = graph
                .id(original.file, value.old())
                .and_then(|id| id.original.as_ref())
                .context("unresolved rig data link")?;
            let target = files
                .get(loc.file)
                .and_then(|f| f.get(loc.old))
                .context("missing linked data")?;
            ensure!(
                target.id_name() == loc.key.name
                    && target.string("id.name").starts_with(&loc.key.code),
                "linked data mismatch"
            );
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
        let lookup = |name: &str| {
            file.ids("OB")
                .find(|v| v.id_name() == name)
                .with_context(|| format!("missing object {name}"))
        };
        let owner = lookup(name)?;
        let id = owner.old();
        let data = resolve(owner.follow("data").context("missing armature ID")?)?;
        let armature = data
            .file()
            .armatures()
            .find(|a| a.old == data.old())
            .context("missing armature data")?;
        let source = ba_blend::pose::pose(owner)?.context("missing pose")?;
        let mut required = vec![id];
        for channel in &source.channels {
            for c in &channel.constraints {
                for target in [c.target, c.pole_target] {
                    if target != 0 {
                        required.push(target)
                    }
                }
            }
        }
        let pose = PosePlan::new(armature, id, &source)?;
        let mut skins = Vec::new();
        for &mesh in meshes {
            let obj = lookup(mesh)?;
            required.push(obj.old());
            skins.push(
                Skin::read(obj, id, &pose, &resolve).with_context(|| format!("binding {mesh}"))?,
            );
        }
        let mut objects = Vec::new();
        let mut done = HashSet::new();
        for mut current in required {
            let mut path = Vec::new();
            while current != 0 && !done.contains(&current) {
                ensure!(
                    path.len() < 256 && !path.iter().any(|v: &Object| v.id == current),
                    "cyclic or too deep object parenting"
                );
                let v = file
                    .get(current)
                    .filter(|v| v.ty() == "Object")
                    .context("missing object parent or target")?;
                let parent = v.ptr("parent");
                path.push(Object {
                    id: current,
                    parent,
                    parent_inverse: Mat4::from_cols_array(&v.floats("parentinv")),
                    base: transform(v, false),
                    delta: transform(v, true),
                    animation: anim_data(v),
                });
                current = parent;
            }
            for obj in path.into_iter().rev() {
                done.insert(obj.id);
                objects.push(obj);
            }
        }
        let mut actions: Vec<_> = file.actions().collect();
        for link in file.linked_ids().filter(|link| link.code == "AC") {
            let source = resolve(file.get(link.old).context("missing action link")?)?;
            let mut action = source
                .file()
                .actions()
                .find(|a| a.old == source.old())
                .context("unresolved action link")?;
            // AnimData in the shot names the local placeholder, not the
            // serialized address used by the master.
            action.old = link.old;
            actions.push(action);
        }
        let dense = objects
            .iter()
            .find(|o| o.id == id)
            .and_then(|o| o.animation.as_ref())
            .and_then(|data| crate::dense::DensePose::bind(data, &actions, &pose));
        let segments = crate::bendy::Segments::new(pose.armature())?;
        if segments.enabled() {
            let world: HashMap<_, _> = file
                .objects()
                .filter(|o| o.old == id || skins.iter().any(|s| s.object == o.old))
                .map(|o| (o.old, Mat4::from_cols_array_2d(&o.matrix_world)))
                .collect();
            let rig = world.get(&id).context("missing armature bind transform")?;
            ensure!(
                rig.determinant().abs() > 1e-20,
                "singular armature bind transform"
            );
            for skin in &mut skins {
                let mesh = world
                    .get(&skin.object)
                    .context("missing skin bind transform")?;
                segments.split(
                    pose.armature(),
                    rig.inverse() * *mesh,
                    &skin.basis,
                    &mut skin.weights,
                );
            }
        }
        Ok(Self {
            id,
            pose,
            objects,
            skins,
            segments,
            actions,
            dense,
            drivers: Drivers::read(owner)?,
        })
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
    pub fn evaluate(&self, frame: f32) -> Result<Frame> {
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
                action::evaluate(data, &self.actions, frame, &Values::new())?
            } else {
                Values::new()
            };
            if obj.id == self.id {
                self.drivers.evaluate(frame, &mut values)?;
                binding::apply_pose(&values, self.pose.names(), &mut channels)?;
            }
            let local = obj.local(&values)?;
            if obj.id == self.id {
                rig_values = values;
            }
            let world = if obj.parent == 0 {
                local
            } else {
                objects.get(&obj.parent).context("missing parent")?.world
                    * obj.parent_inverse
                    * local
            };
            ensure!(world.is_finite(), "invalid object transform");
            objects.insert(obj.id, ObjectSpace { world, local });
        }
        let world = objects.get(&self.id).context("missing rig")?.world;
        let bones = self
            .pose
            .evaluate(&channels, world, &objects, &rig_values)?;
        let deform = self.segments.matrices(self.pose.armature(), &bones)?;
        let mut skins = Vec::with_capacity(self.skins.len());
        for skin in &self.skins {
            let mesh = objects.get(&skin.object).context("missing skin")?.world;
            ensure!(mesh.determinant().abs() > 1e-20, "singular mesh transform");
            let pre = world.inverse() * mesh;
            let post = mesh.inverse() * world;
            let palette = if skin.dual_quaternion {
                deform.clone()
            } else {
                deform.iter().map(|&m| post * m * pre).collect()
            };
            skins.push(SkinFrame {
                to_armature: pre,
                to_mesh: post,
                palette,
                coefficients: skin.coefficients(&self.actions, frame)?,
            });
        }
        Ok(Frame {
            world,
            bones,
            skins,
        })
    }
}
