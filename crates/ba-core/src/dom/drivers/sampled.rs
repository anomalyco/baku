//! What the animation makes of a property at the scene's frame.

use crate::dom::{Handle, NativeEngine, Result};
use ba_anim::action::Values;

impl NativeEngine {
    /// The values the animation gives the property `path` of `h` at the scene's current
    /// frame, one for each of its `len` elements, None for an element nothing animates; None
    /// when nothing animates the property at all. These are the F-curves of the active
    /// action and the NLA, then the drivers the engine evaluates, as the evaluated scene
    /// samples them: the authored value in the document is not changed by either.
    pub fn animated_values(
        &self,
        h: Handle,
        path: &str,
        len: usize,
    ) -> Result<Option<Vec<Option<f32>>>> {
        // A path that names no channel has no animation.
        let Ok(target) = self.driver_full_path(h, path) else {
            return Ok(None);
        };
        let file = self.document();
        let id = target.target_key.value(file)?;
        let Some(adt) = id.follow("adt") else {
            return Ok(None);
        };
        let scene = self.value(self.active_scene()?)?;
        let frame = scene.int("r.cfra") as f32 + scene.float("r.subframe");
        let mut values = Values::new();
        if let Some(data) = ba_anim::action::anim_data(id)
            && (data.action != 0 || !data.tracks.is_empty())
        {
            // Only the actions this ID plays are read.
            let wanted = |old: u64| {
                old == data.action
                    || data
                        .tracks
                        .iter()
                        .flat_map(|track| &track.strips)
                        .any(|strip| strip.action == old)
            };
            let actions: Vec<_> = file
                .ids("AC")
                .filter(|action| wanted(action.old()))
                .filter_map(ba_blend::rig::action)
                .collect();
            if let Ok(sampled) = ba_anim::action::evaluate(&data, &actions, frame, &Values::new()) {
                values = sampled;
            }
        }
        // A driver the engine does not evaluate leaves its channel as authored.
        if adt.ptr("drivers.first") != 0
            && let Ok(drivers) = ba_anim::driver::Drivers::read(id)
        {
            let mut driven = values.clone();
            if drivers.evaluate(frame, &mut driven).is_ok() {
                values = driven;
            }
        }
        let sampled: Vec<Option<f32>> = (0..len)
            .map(|index| {
                let index = i32::try_from(index).ok()?;
                values
                    .get(&(target.full_path.clone(), index))
                    .copied()
                    .filter(|value| value.is_finite())
            })
            .collect();
        Ok(sampled.iter().any(Option::is_some).then_some(sampled))
    }
}
