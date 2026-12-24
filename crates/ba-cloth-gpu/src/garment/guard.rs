//! The promise that cloth never passes through cloth.
//!
//! Every substep starts without crossings and every vertex moves on a straight
//! line, so two features stay apart if one plane parts them at both ends of the
//! way. Pairs without such a plane are cut back across the plane that is
//! nearest to being one, with equal and opposite momentum. Where cuts keep
//! undoing each other, the features and all that is tied to them move as one.
use super::body::Fence;
use super::cloth_contact::size;
use super::gpu;
use super::gpu::ComputePass;
use super::sim::Core;
use crate::Result;
use wgpu::{BindGroup, Buffer, ComputePipeline};

/// Rounds of cuts before zones.
const CUTS: usize = 2;
/// Rounds of zones after which bodies may push back.
const FENCED: usize = 2;
/// Steps by which zones find together in one round. Each doubles the reach.
const TIES: usize = 4;

pub(crate) struct Guard {
    check: ComputePipeline,
    plan_cut: ComputePipeline,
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
    /// Rounds of zones. None are needed most of the time.
    zones: usize,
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
            check: kernel("check"),
            plan_cut: planner("plan_cut"),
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
            zones: 0,
        }
    }

    /// After a frame in which zones took this many rounds.
    pub fn settle(&mut self, used: usize) {
        self.zones = if used == 0 { self.zones / 2 } else { used + 1 };
    }

    /// More rounds, after `left` pairs still crossed at the end of the last run.
    pub fn insist(&mut self, left: u32) -> Result<bool> {
        self.zones = (2 * self.zones).max(1);
        if self.zones > 512 {
            return Err(format!(
                "{left} pairs of cloth features cannot be kept apart"
            ));
        }
        Ok(true)
    }

    pub fn encode(
        &self,
        core: &Core,
        pass: &mut ComputePass<'_>,
        sizes: &Buffer,
        bind: &BindGroup,
        plan: &BindGroup,
        fence: Option<&Fence>,
    ) {
        let sized = |pass: &mut ComputePass<'_>, kernel, at| {
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups_indirect(sizes, at);
        };
        let planned = |pass: &mut ComputePass<'_>, kernel| {
            pass.set_bind_group(1, plan, &[]);
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(1, bind, &[]);
        };
        let fenced = |pass: &mut ComputePass<'_>| {
            if let Some(fence) = fence {
                fence.set(pass);
                pass.dispatch_workgroups_indirect(sizes, size::MOVED);
                pass.set_bind_group(1, bind, &[]);
            }
        };
        for round in 0..CUTS + self.zones {
            let pairs = if round == 0 { size::PAIRS } else { size::AGAIN };
            sized(pass, &self.check, pairs);
            if round < CUTS {
                planned(pass, &self.plan_cut);
                sized(pass, &self.cut, size::CUTS);
                sized(pass, &self.yield_way, size::MOVED);
                fenced(pass);
                continue;
            }
            planned(pass, &self.plan_zones);
            sized(pass, &self.untie, size::FIRST);
            for _ in 0..TIES {
                sized(pass, &self.tie, size::CUTS);
                sized(pass, &self.shorten, size::MOVED);
            }
            sized(pass, &self.clear_totals, size::MOVED);
            sized(pass, &self.gather, size::MOVED);
            sized(pass, &self.carry, size::MOVED);
            // Zones have the last word. A body that kept moving parts of them away
            // would never let them settle.
            if round < CUTS + FENCED {
                fenced(pass);
            }
        }
        sized(pass, &self.check, size::AGAIN);
        pass.set_pipeline(&self.finish);
        core.dispatch(pass, core.vertices, 256);
    }
}
