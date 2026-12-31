//! Direct sampling for dense, uniformly keyed motion-capture channels.
//! Store input keys in frame-major order and resolve RNA once at binding.
//! Every other action (including NLA and modifiers) uses the general evaluator.
use crate::{armature::Transform, pose::PosePlan};
use ba_data_abi::blend::rig::{Action, AnimData};

enum Channel {
    Location(usize),
    Euler(usize),
    Quaternion(usize),
    Scale(usize),
}
struct Bound {
    bone: usize,
    channel: Channel,
}

pub(super) struct DensePose {
    first: f32,
    rows: usize,
    bindings: Vec<Bound>,
    samples: Vec<f32>,
}

impl DensePose {
    pub(super) fn bind(data: &AnimData, actions: &[Action], pose: &PosePlan) -> Option<Self> {
        if !data.tracks.is_empty()
            || data.action == 0
            || data.flags != 0
            || data.blend_mode != 0
            || data.influence != 1.0
        {
            return None;
        }
        let action = actions.iter().find(|a| a.old == data.action)?;
        let [layer] = action.layers.as_slice() else {
            return None;
        };
        let [strip] = layer.strips.as_slice() else {
            return None;
        };
        let [bag] = strip.channelbags.as_slice() else {
            return None;
        };
        if layer.mix_mode != 0
            || layer.flags != 0
            || layer.influence != 1.0
            || strip.frame_offset != 0.0
            || strip.strip_type != 0
            || bag.slot_handle != data.slot_handle
        {
            return None;
        }
        let first_curve = bag.fcurves.first()?;
        let rows = first_curve.keys().len();
        let first = first_curve.keys().first()?.frame;
        if rows < 2
            || !first.is_finite()
            || first.abs() > 1e6
            || first < strip.frame_start
            || first + (rows - 1) as f32 > strip.frame_end
        {
            return None;
        }
        let cols = bag.fcurves.len();
        let mut bindings = Vec::with_capacity(cols);
        let count = rows.checked_mul(cols)?;
        if count > 262144 {
            return None;
        }
        let mut samples = vec![0.; count];
        for (col, c) in bag.fcurves.iter().enumerate() {
            if c.flag & !15 != 0 || c.cycles.is_some() || c.keys().len() != rows {
                return None;
            }
            let (name, prop) = c.path().strip_prefix("pose.bones[\"")?.split_once("\"].")?;
            if name.contains('\\') {
                return None;
            }
            let bone = *pose.names().get(name)?;
            let component = usize::try_from(c.array_index).ok()?;
            let channel = match prop {
                "location" if component < 3 => Channel::Location(component),
                "rotation_euler" if component < 3 => Channel::Euler(component),
                "rotation_quaternion" if component < 4 => Channel::Quaternion((component + 3) % 4),
                "scale" if component < 3 => Channel::Scale(component),
                _ => return None,
            };
            bindings.push(Bound { bone, channel });
            for (row, k) in c.keys().iter().enumerate() {
                if k.frame != first + row as f32 || k.interpolation != 1 || !k.value.is_finite() {
                    return None;
                }
                *samples.get_mut(row * cols + col)? = k.value;
            }
        }
        Some(Self {
            first,
            rows,
            bindings,
            samples,
        })
    }

    pub(super) fn sample(&self, time: f32, pose: &mut [Transform]) -> bool {
        let offset = time - self.first;
        if !(0.0..=(self.rows - 1) as f32).contains(&offset) {
            return false;
        }
        let lower = offset as usize;
        let frac = offset - lower as f32;
        let frac = if frac <= 1e-4 {
            0.
        } else if 1. - frac <= 1e-4 {
            1.
        } else {
            frac
        };
        let cols = self.bindings.len();
        let lo = &self.samples[lower * cols..][..cols];
        let hi = &self.samples[(lower + 1).min(self.rows - 1) * cols..][..cols];
        for ((b, &a), &z) in self.bindings.iter().zip(lo).zip(hi) {
            let value = if frac == 0.0 { a } else { a + (z - a) * frac };
            let t = &mut pose[b.bone];
            let dest = match b.channel {
                Channel::Location(i) => &mut t.location[i],
                Channel::Euler(i) => &mut t.rotation_euler[i],
                Channel::Quaternion(i) => {
                    let mut q = t.rotation_quaternion.to_array();
                    q[i] = value;
                    t.rotation_quaternion = glam::Quat::from_array(q);
                    continue;
                }
                Channel::Scale(i) => &mut t.scale[i],
            };
            *dest = value;
        }
        true
    }
}
