//! Bind external Copy targets once. The external pose is sampled at the
//! identical time, in its own armature space. It does not share bone IDs,
//! rest matrices or animation slots with the owner.
use super::{ObjectSpace, Rig};
use crate::armature::convert_local;
use anyhow::{Context, Result, ensure};
use ba_blend::{
    Value,
    pose::{self, Constraint},
};
use std::collections::HashMap;

struct Target {
    proxy: u64,
    bone: usize,
    space: i32,
    head_tail: f32,
}
struct Source {
    rig: Rig,
    targets: Vec<Target>,
}

#[derive(Default)]
pub(super) struct Sources {
    rigs: HashMap<u64, Source>,
    count: u64,
}

impl Sources {
    pub(super) fn bind<'a>(
        &mut self,
        object: Value<'a>,
        c: &mut Constraint,
        resolve: &impl Fn(Value<'a>) -> Result<Value<'a>>,
    ) -> Result<()> {
        ensure!(
            matches!(
                c.kind,
                pose::COPY_LOCATION
                    | pose::COPY_ROTATION
                    | pose::COPY_SCALE
                    | pose::COPY_TRANSFORMS
                    | crate::constraints::stretch_to::KIND
                    | crate::constraints::transform_constraint::KIND
            ) && matches!(c.target_space, 0..=2),
            "unsupported external bone target"
        );
        if !self.rigs.contains_key(&c.target) {
            ensure!(self.rigs.len() < 16, "external pose limit");
            // One level only: never recurse through a dependency cycle.
            let rig = Rig::bind_resolved(object.file(), object.id_name(), &[], resolve, false)?;
            self.rigs.insert(
                c.target,
                Source {
                    rig,
                    targets: Vec::new(),
                },
            );
        }
        let source = self
            .rigs
            .get_mut(&c.target)
            .context("missing source armature")?;
        let bone = *source
            .rig
            .pose()
            .names()
            .get(&c.subtarget)
            .context("missing external bone")?;
        // Scope allocates real object IDs up from 1; temporary constraint
        // targets count down from u64::MAX.
        let proxy = u64::MAX - self.count;
        self.count += 1;
        source.targets.push(Target {
            proxy,
            bone,
            space: c.target_space,
            head_tail: c.head_tail,
        });
        c.target = proxy;
        c.head_tail = 0.;
        c.subtarget.clear();
        Ok(())
    }

    pub(super) fn sample(&self, frame: f32, objects: &mut HashMap<u64, ObjectSpace>) -> Result<()> {
        for source in self.rigs.values() {
            let sample = source.rig.evaluate(frame)?;
            let armature = source.rig.pose().armature();
            for target in &source.targets {
                let i = target.bone;
                let mut m = sample.bones[i];
                m.w_axis += m.y_axis * (target.head_tail * armature.bones[i].length);
                let value = match target.space {
                    0 => sample.world * m,
                    1 => convert_local(armature, i, &sample.bones, m, true)?,
                    _ => m,
                };
                ensure!(value.is_finite(), "invalid external pose");
                objects.insert(
                    target.proxy,
                    ObjectSpace {
                        world: value,
                        local: value,
                    },
                );
            }
        }
        Ok(())
    }
}
