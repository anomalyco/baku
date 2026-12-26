//! The promise that cloth never passes through cloth.
//!
//! Every substep starts without crossings and every vertex moves on a straight
//! line, so two features stay apart if one plane parts them at both ends of the
//! way. Pairs without such a plane are cut back across the plane that is
//! nearest to being one, with equal and opposite momentum. Where cuts keep
//! undoing each other, the features and all that is tied to them move as one.
//!
//! Cuts and zones are rare. They are only recorded for frames that need them.
use super::body::Fence;
use super::cloth_contact::{LateSearch, PATIENCE, Record, size};
use super::gpu;
use super::sim::Core;
use wgpu::ComputePipeline;

/// Rounds of cuts before zones.
const CUTS: usize = 2;
/// Rounds of zones after which bodies may push back.
const FENCED: usize = 16;
/// Steps by which zones find together in one round. Each doubles the reach.
const TIES: usize = 4;

pub(crate) struct Guard {
    plan_watch: ComputePipeline,
    plan_check: ComputePipeline,
    watch: ComputePipeline,
    keep_in_path: ComputePipeline,
    check: ComputePipeline,
    cut: ComputePipeline,
    yield_way: ComputePipeline,
    cut_held: ComputePipeline,
    yield_held: ComputePipeline,
    plan_zones: ComputePipeline,
    untie: ComputePipeline,
    tie: ComputePipeline,
    shorten: ComputePipeline,
    clear_totals: ComputePipeline,
    gather: ComputePipeline,
    carry: ComputePipeline,
    plan_finish: ComputePipeline,
    finish: ComputePipeline,
    /// Rounds of cuts and of zones that are recorded.
    rounds: [usize; 2],
    /// Frames since each was last needed.
    unused: [u32; 2],
}

impl Guard {
    pub fn new(
        core: &Core,
        shared: &str,
        layout: &wgpu::BindGroupLayout,
        planner: impl Fn(&str) -> ComputePipeline,
    ) -> Self {
        let source = [shared, include_str!("guard.wgsl")].concat();
        let module = gpu::shader(&core.ctx, "cloth guard", &source);
        let kernel = |entry| gpu::kernel(&core.ctx, &module, entry, &core.layout, Some(layout));
        Self {
            plan_watch: planner("plan_watch"),
            plan_check: planner("plan_check"),
            watch: kernel("watch"),
            keep_in_path: kernel("keep_in_path"),
            check: kernel("check"),
            cut: kernel("cut"),
            yield_way: kernel("yield_way"),
            cut_held: kernel("cut_held"),
            yield_held: kernel("yield_held"),
            plan_zones: planner("plan_zones"),
            untie: kernel("untie"),
            tie: kernel("tie"),
            shorten: kernel("shorten"),
            clear_totals: kernel("clear_totals"),
            gather: kernel("gather"),
            carry: kernel("carry"),
            plan_finish: planner("plan_finish"),
            finish: kernel("finish"),
            rounds: [0; 2],
            unused: [0; 2],
        }
    }

    /// After a frame that needed cuts, and this many rounds of zones.
    pub fn settle(&mut self, cut: bool, zones: usize) {
        for (k, used) in [cut, zones > 0].into_iter().enumerate() {
            self.unused[k] = if used { 0 } else { self.unused[k] + 1 };
            if self.unused[k] >= PATIENCE {
                self.rounds[k] = 0;
            }
        }
        if cut {
            self.rounds[0] = self.rounds[0].max(CUTS);
        }
        if zones > 0 {
            // One in reserve.
            self.rounds[1] = self.rounds[1].min(zones + 1);
        }
    }

    /// Ensures cut rounds are recorded (0-workgroup indirect when no cuts occur)
    /// so body-fence pushes and new crossings during untangling are resolved
    /// in-substep without a whole-frame retry.
    pub fn ensure_cuts(&mut self) {
        self.rounds[0] = self.rounds[0].max(CUTS);
    }

    /// More rounds after pairs still crossed at the end of the last run. False
    /// when that did not help before.
    pub fn insist(&mut self) -> bool {
        self.unused = [0; 2];
        next_rounds(&mut self.rounds)
    }

    /// Ends a substep in which nothing was near.
    pub fn watch(&self, to: &mut Record) {
        to.plan(&self.plan_watch);
        to.vertices(&self.watch);
    }

    pub fn encode(
        &self,
        to: &mut Record,
        plan: &ComputePipeline,
        fence: Option<&Fence>,
        late: &LateSearch<'_>,
    ) {
        to.sized(&self.keep_in_path, size::FENCE);
        to.plan(&self.plan_check);
        to.sized(&self.check, size::NEAR);
        for _ in 0..self.rounds[0] {
            to.plan(plan);
            to.sized(&self.cut, size::CUTS);
            to.sized(&self.yield_way, size::MOVED);
            to.fence(fence, Some(size::MOVED));
            to.expand_late(late, size::MOVED);
            to.sized(&self.keep_in_path, size::MOVED);
            to.plan(&self.plan_check);
            to.sized(&self.check, size::AGAIN);
        }
        for round in 0..self.rounds[1] {
            to.plan(&self.plan_zones);
            if round == 0 {
                to.sized(&self.untie, size::FIRST);
            }
            for _ in 0..TIES {
                to.sized(&self.tie, size::CUTS);
                to.sized(&self.shorten, size::MOVED);
            }
            to.sized(&self.clear_totals, size::MOVED);
            to.sized(&self.gather, size::MOVED);
            to.sized(&self.carry, size::MOVED);
            if round > 0 {
                to.sized(&self.cut_held, size::CUTS);
                to.sized(&self.yield_held, size::MOVED);
            }
            // `apply_fence` marks body-backed vertices 1000x heavier so the
            // next `gather`/`carry` lifts the whole rigid zone clear of the
            // body; after `FENCED` rounds zones settle opposing-body pinches.
            if round < FENCED {
                to.fence(fence, Some(size::MOVED));
            }
            to.expand_late(late, size::MOVED);
            to.sized(&self.keep_in_path, size::MOVED);
            to.plan(&self.plan_check);
            to.sized(&self.check, size::AGAIN);
        }
        to.plan(&self.plan_finish);
        to.vertices(&self.finish);
    }
}

fn next_rounds(rounds: &mut [usize; 2]) -> bool {
    match *rounds {
        [0, zones] => {
            rounds[0] = CUTS;
            rounds[1] = (2 * zones).max(4);
        }
        [_, zones] if zones < 32 => rounds[1] = (2 * zones).max(4),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insist_jumps_zones_to_at_least_four_and_doubles() {
        let mut rounds = [0, 0];
        assert!(next_rounds(&mut rounds));
        assert_eq!(rounds, [CUTS, 4]);
        assert!(next_rounds(&mut rounds));
        assert_eq!(rounds, [CUTS, 8]);
        assert!(next_rounds(&mut rounds));
        assert_eq!(rounds, [CUTS, 16]);
        assert!(next_rounds(&mut rounds));
        assert_eq!(rounds, [CUTS, 32]);
        assert!(!next_rounds(&mut rounds));

        let mut cuts_only = [CUTS, 0];
        assert!(next_rounds(&mut cuts_only));
        assert_eq!(cuts_only, [CUTS, 4]);

        let mut kept_zones = [0, 3];
        assert!(next_rounds(&mut kept_zones));
        assert_eq!(kept_zones, [CUTS, 6]);
    }
}
