//! Isolated 48 kHz slices, each with its own BS.1770 grid and FIR drain.
use crate::{meter::Levels, time::Rate};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::ops::Range;

const MAX_WINDOWS: usize = 4096;
const MAX_WORK: usize = 64_000_000;

pub(crate) enum Ranges {
    Step(usize),
    Explicit(Vec<Range<usize>>),
}

impl Ranges {
    pub fn parse(args: &mut Value, timeline: Option<Rate>) -> Result<Self> {
        let map = args.as_object_mut().context("expected window arguments")?;
        if let Some(step) = map.remove("step_ms") {
            let ms = step
                .as_u64()
                .filter(|&n| n > 0)
                .context("expected positive integer step_ms")?;
            return Ok(Self::Step(usize::try_from(
                ms.checked_mul(48).context("step_ms overflow")?,
            )?));
        }
        let windows = map
            .remove("windows")
            .context("expected windows or step_ms")?;
        let rows = windows.as_array().context("windows must be an array")?;
        ensure!(
            (1..=MAX_WINDOWS).contains(&rows.len()),
            "expected 1..={MAX_WINDOWS} windows"
        );
        let unit = map.remove("unit").unwrap_or(json!("samples"));
        let rate = match unit.as_str() {
            Some("samples" | "seconds") => None,
            Some("frames") => Some(match timeline {
                Some(rate) => rate,
                None => serde_json::from_value(
                    map.remove("rate")
                        .context("file frames need rate [num,den]")?,
                )?,
            }),
            _ => bail!("unit must be samples, seconds or frames"),
        };
        let sample = |value: &Value| -> Result<usize> {
            if let Some(rate) = rate {
                let frame = value
                    .as_u64()
                    .context("expected nonnegative integer frame")?;
                return Ok(usize::try_from(rate.sample(i64::try_from(frame)?)?)?);
            }
            if unit == "seconds" {
                let seconds = value
                    .as_f64()
                    .filter(|&s| s >= 0.)
                    .context("expected nonnegative seconds")?;
                return Ok((seconds * 48000.).round() as usize);
            }
            Ok(usize::try_from(
                value
                    .as_u64()
                    .context("expected nonnegative integer sample")?,
            )?)
        };
        let mut ranges = Vec::with_capacity(rows.len());
        let mut work = 0;
        for row in rows {
            let Some([a, b]) = row.as_array().map(Vec::as_slice) else {
                bail!("expected [start,end] window")
            };
            let range = sample(a)?..sample(b)?;
            ensure!(
                !range.is_empty() && range.len() <= MAX_WORK - work,
                "empty, reversed or excessive window"
            );
            work += range.len();
            ranges.push(range);
        }
        Ok(Self::Explicit(ranges))
    }

    pub fn measure(self, pcm: &[f32], channels: usize) -> Result<Vec<Value>> {
        let n = pcm.len() / 2;
        let ranges = match self {
            Self::Step(step) => {
                ensure!(
                    n > 0 && n <= MAX_WORK && n.div_ceil(step) <= MAX_WINDOWS,
                    "empty track or more than {MAX_WINDOWS} windows / {MAX_WORK} samples"
                );
                (0..n)
                    .step_by(step)
                    .map(|a| a..a.saturating_add(step).min(n))
                    .collect()
            }
            Self::Explicit(ranges) => {
                ensure!(
                    ranges.iter().all(|r| r.end <= n),
                    "window outside track (0..{n})"
                );
                ranges
            }
        };
        ranges
            .into_par_iter()
            .map(|r| {
                let mut levels = Levels::new(r.len())?;
                levels.push(&pcm[2 * r.start..2 * r.end], 0, channels)?;
                let clipped = levels.clipped;
                let m = levels.finish(r.len())?;
                let mut row = m.report(r.start, r.end, clipped);
                row["timeline_peak_sample"] = json!(r.start + m.peak_sample);
                Ok(row)
            })
            .collect()
    }
}
