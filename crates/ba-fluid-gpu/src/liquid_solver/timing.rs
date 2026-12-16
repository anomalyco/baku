//! Opt-in per-frame timestamps. The first stamp is the baseline; every
//! subsequent label names the stage that just finished, across pass breaks.
use std::{collections::BTreeMap, fmt::Write, sync::Mutex};

use crate::{
    FluidResult,
    gpu_context::{GpuContext, timing_features},
};

pub(super) struct Timing {
    queries: wgpu::QuerySet,
    results: wgpu::Buffer,
    labels: Mutex<Vec<&'static str>>,
}

impl Timing {
    pub(super) fn new(ctx: &GpuContext, max_substeps: u32) -> Option<Self> {
        let features = timing_features()?;
        if !ctx.device.features().contains(features) {
            return None;
        }

        // Room for up to 80 stages per substep plus frame-wide work.
        // Domain validation caps max_substeps at 64.
        let count = 80 * max_substeps + 8;
        let label = Some("ba-fluid-gpu liquid timestamps");
        let queries = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label,
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let results = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: u64::from(count * wgpu::QUERY_SIZE),
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Some(Self {
            queries,
            results,
            labels: Mutex::new(Vec::with_capacity(count as usize)),
        })
    }

    pub(super) fn begin(&self) {
        self.labels.lock().unwrap().clear();
    }

    pub(super) fn stamp(&self, pass: &mut wgpu::ComputePass<'_>, label: &'static str) {
        let mut labels = self.labels.lock().unwrap();
        let index = labels.len() as u32;
        if index < self.queries.count() {
            pass.write_timestamp(&self.queries, index);
        }
        labels.push(label);
    }

    pub(super) fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let count = self.labels.lock().unwrap().len() as u32;
        if (2..=self.queries.count()).contains(&count) {
            encoder.resolve_query_set(&self.queries, 0..count, &self.results, 0);
        }
    }

    pub(super) fn report(&self, ctx: &GpuContext) -> FluidResult<()> {
        let labels = self.labels.lock().unwrap();
        let count = labels.len();
        if count > self.queries.count() as usize {
            eprintln!("BA_FLUID_TIMINGS: timestamp capacity exceeded, skipping frame");
            return Ok(());
        }
        if count < 2 {
            return Ok(());
        }
        let ticks = ctx.read_buffer_typed::<u64>(&self.results, count)?;
        let ms = f64::from(ctx.queue.get_timestamp_period()) / 1_000_000.0;
        let mut stages = BTreeMap::new();
        for (&label, pair) in labels[1..].iter().zip(ticks.windows(2)) {
            *stages.entry(label).or_insert(0.0) += pair[1].saturating_sub(pair[0]) as f64 * ms;
        }
        let mut line = format!("liquid GPU ms: total={:.3}", stages.values().sum::<f64>());
        for (label, elapsed) in stages {
            write!(line, " {label}={elapsed:.3}").unwrap();
        }
        eprintln!("{line}");
        Ok(())
    }
}
