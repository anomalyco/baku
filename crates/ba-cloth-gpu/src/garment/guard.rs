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
use super::cloth_contact::{PATIENCE, Record, size};
use super::gpu;
use super::sim::Core;
use wgpu::ComputePipeline;

/// Rounds of cuts before zones.
const CUTS: usize = 2;
/// Rounds of zones after which bodies may push back.
const FENCED: usize = 2;
/// Steps by which zones find together in one round. Each doubles the reach.
const TIES: usize = 4;

pub(crate) struct Guard {
    watch: ComputePipeline,
    check: ComputePipeline,
    cut: ComputePipeline,
    yield_way: ComputePipeline,
    plan_zones: ComputePipeline,
    untie: ComputePipeline,
    tie: ComputePipeline,
    shorten: ComputePipeline,
    clear_totals: ComputePipeline,
    gather: ComputePipeline,
    carry: ComputePipeline,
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
            watch: kernel("watch"),
            check: kernel("check"),
            cut: kernel("cut"),
            yield_way: kernel("yield_way"),
            plan_zones: planner("plan_zones"),
            untie: kernel("untie"),
            tie: kernel("tie"),
            shorten: kernel("shorten"),
            clear_totals: kernel("clear_totals"),
            gather: kernel("gather"),
            carry: kernel("carry"),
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
        if zones > 0 {
            // One in reserve.
            self.rounds[1] = self.rounds[1].min(zones + 1);
        }
    }

    /// More rounds after pairs still crossed at the end of the last run. False
    /// when that did not help before.
    pub fn insist(&mut self) -> bool {
        self.unused = [0; 2];
        match self.rounds {
            [0, _] => self.rounds[0] = CUTS,
            [_, 0] => self.rounds[1] = 2,
            [_, zones] if zones < 32 => self.rounds[1] = 4 * zones,
            _ => return false,
        }
        true
    }

    /// Ends a substep in which nothing was near.
    pub fn watch(&self, to: &mut Record) {
        to.vertices(&self.watch);
    }

    pub fn encode(&self, to: &mut Record, plan: &ComputePipeline, fence: Option<&Fence>) {
        to.sized(&self.check, size::NEAR);
        for _ in 0..self.rounds[0] {
            to.plan(plan);
            to.sized(&self.cut, size::CUTS);
            to.sized(&self.yield_way, size::MOVED);
            to.fence(fence, Some(size::MOVED));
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
            // Zones have the last word. A body that kept moving parts of them away
            // would never let them settle.
            if round < FENCED {
                to.fence(fence, Some(size::MOVED));
            }
            to.sized(&self.check, size::AGAIN);
        }
        to.vertices(&self.finish);
    }
}
