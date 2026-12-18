//! Capture once per (object, frame) on Blender's thread. Only owned mesh
//! snapshots reach Rayon; indexed collection preserves the caller's order.
use super::{Geometry, capture::Source, classify, measure, mesh, unit_scale_cm, validation};
use crate::handlers::jobs;
use crate::{CommandContext, handlers::asset::rna::R};
use ba_protocol::{CommandError, ErrorCode, GpuMode};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::sync::Arc;

struct Request {
    names: Vec<String>,
    pairs: Vec<[usize; 2]>,
    frames: Option<Vec<i64>>,
}

impl Request {
    fn parse(p: &Value) -> Result<Self, CommandError> {
        let mut names = Vec::new();
        let mut pairs = Vec::new();
        let mut add = |pair: &Value| {
            let a = pair["a"].as_str().or_else(|| pair[0].as_str());
            let b = pair["b"].as_str().or_else(|| pair[1].as_str());
            let (Some(a), Some(b)) = (a, b) else {
                return Err(validation("Expected a and b for each pair"));
            };
            if a == b {
                return Err(validation("Expected distinct objects"));
            }
            let indices = [a, b].map(|name| {
                names.iter().position(|n| n == name).unwrap_or_else(|| {
                    names.push(name.to_owned());
                    names.len() - 1
                })
            });
            pairs.push(indices);
            Ok(())
        };
        if let Some(value) = p.get("pairs") {
            let list = value
                .as_array()
                .ok_or_else(|| validation("Expected an array of pairs"))?;
            if p.get("a").is_some() || p.get("b").is_some() || !(1..=64).contains(&list.len()) {
                return Err(validation("Pass a,b or 1–64 pairs, not both"));
            }
            for pair in list {
                if !matches!(pair, Value::Array(v) if v.len()==2)
                    && !matches!(pair,Value::Object(v) if v.len()==2)
                {
                    return Err(validation("Expected {a,b} or [a,b] for each pair"));
                }
                add(pair)?;
            }
        } else {
            add(p)?;
        }

        let range = ["frame_start", "frame_end", "frame_step"]
            .iter()
            .any(|k| p.get(k).is_some());
        if (range && p.get("frames").is_some())
            || ((range || p.get("frames").is_some()) && p.get("frame").is_some())
        {
            return Err(validation("Choose frame, frames or a frame range"));
        }
        let frame = |v: &Value| {
            v.as_i64()
                .filter(|f| (-1048574..=1048574).contains(f))
                .ok_or_else(|| validation("Expected a valid integer frame"))
        };
        let frames = if range {
            let start = frame(&p["frame_start"])?;
            let end = frame(&p["frame_end"])?;
            let step = p
                .get("frame_step")
                .map_or(Some(1), Value::as_i64)
                .filter(|&s| s > 0)
                .ok_or_else(|| validation("Expected positive frame_step"))?;
            if end < start || (end - start) / step >= 256 {
                return Err(validation("Expected an ascending range of 1–256 frames"));
            }
            Some(
                (0..=(end - start) / step)
                    .map(|i| start + i * step)
                    .collect(),
            )
        } else if let Some(value) = p.get("frames") {
            let list = value
                .as_array()
                .ok_or_else(|| validation("Expected an array of frames"))?;
            if !(1..=256).contains(&list.len()) {
                return Err(validation("Expected 1–256 frames"));
            }
            Some(list.iter().map(frame).collect::<Result<_, _>>()?)
        } else {
            p.get("frame")
                .map(|v| frame(v).map(|f| vec![f]))
                .transpose()?
        };
        Ok(Self {
            names,
            pairs,
            frames,
        })
    }
}

struct Sample {
    meshes: Vec<Arc<Geometry>>,
    mm: f64,
}

pub(super) fn run(
    ctx: &CommandContext<'_>,
    p: &Value,
    contact: f64,
    near: f64,
) -> Result<Value, CommandError> {
    let req = Request::parse(p)?;
    crate::handlers::scene::with_viewport_enabled(ctx.engine, &req.names, || {
        mesh::with_sweep(|sweep| {
            let scene = R::context()
                .and_then(|c| c.ptr("scene"))
                .map_err(validation)?;
            let current = [i64::from(scene.int("frame_current").map_err(validation)?)];
            let frames = req.frames.as_deref().unwrap_or(&current);
            let mut rows = Vec::new();
            let mut worst: Option<(f64, bool, i64, usize, &str)> = None;
            let mut failing = Vec::new();
            let mut cursor = 0;
            let mut gpu_meshes = std::collections::BTreeSet::new();
            let cancelled = jobs::cancel_check();
            while cursor < frames.len() {
                // Bound resident triangle/BVH storage even on long, dense shots.
                let mut samples = Vec::new();
                let mut elements = 0;
                let chunk = &frames[cursor..(cursor + 64).min(frames.len())];
                if req.frames.is_some() {
                    sweep.seek(chunk[0]).map_err(validation)?;
                }
                let allow_gpu = !matches!(ctx.config.gpu, GpuMode::Off) && chunk.len() > 1;
                let mut sources =
                    crate::handlers::scene::with_viewport_enabled(ctx.engine, &req.names, || {
                        Ok(req
                            .names
                            .iter()
                            .map(|name| {
                                Source::prepare(scene, name, allow_gpu).unwrap_or(Source::Blender)
                            })
                            .collect::<Vec<_>>())
                    })?;
                let solved =
                    super::capture::try_poses(ctx, scene, sweep, &req.names, &mut sources, chunk)?;
                for (name, src) in req.names.iter().zip(&mut sources) {
                    if matches!(src, Source::Poses(_)) {
                        if solved {
                            gpu_meshes.insert(name);
                        } else {
                            *src = Source::Blender;
                        }
                    }
                }
                for (index, &f) in chunk.iter().enumerate() {
                    if cancelled() {
                        return Err(CommandError::new(
                            ErrorCode::JobCancelled,
                            "Clearance cancelled",
                        ));
                    }
                    if !solved && index > 0 {
                        sweep.seek(f).map_err(validation)?;
                    }
                    let sample = crate::handlers::scene::with_viewport_enabled(
                        ctx.engine,
                        &req.names,
                        || {
                            let mut meshes = Vec::with_capacity(sources.len());
                            for (source, name) in sources.iter().zip(&req.names) {
                                let g = source.read(scene, name, index)?;
                                if index == 0
                                    || !matches!(source,Source::Fixed{geometry,..} if Arc::ptr_eq(geometry,&g))
                                {
                                    elements += g.points.len() + g.faces.len();
                                }
                                meshes.push(g);
                            }
                            Ok(Sample {
                                meshes,
                                mm: unit_scale_cm(scene) * 10.,
                            })
                        },
                    )?;
                    samples.push(sample);
                    if !solved && elements >= 2_000_000 {
                        break;
                    }
                }
                let n = req.pairs.len();
                crate::phases::start();
                let results = (0..samples.len() * n)
                    .into_par_iter()
                    .map(|i| {
                        if cancelled() {
                            return Err(CommandError::new(
                                ErrorCode::JobCancelled,
                                "Clearance cancelled",
                            ));
                        }
                        let s = &samples[i / n];
                        let [mut a, mut b] = req.pairs[i % n];
                        if req.names[a] > req.names[b] {
                            std::mem::swap(&mut a, &mut b);
                        }
                        let x = &s.meshes[a];
                        let y = &s.meshes[b];
                        let (d, _, _, hit) = measure(x, y);
                        Ok((d * s.mm, hit))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                for (i, (signed, hit)) in results.into_iter().enumerate() {
                    let f = frames[cursor + i / n];
                    let state = classify(signed, hit, contact, near)?;
                    if hit && !failing.contains(&f) {
                        failing.push(f);
                    }
                    if worst.is_none_or(|(d, h, ..)| if hit == h { signed < d } else { hit }) {
                        worst = Some((signed, hit, f, i % n, state));
                    }
                    rows.push(json!({"frame":f,"pair":i%n,"state":state,"signed_distance_mm":signed,"gap_mm":signed.max(0.)}));
                }
                crate::phases::stop();
                cursor += samples.len();
            }
            let (signed, _, frame, pair, state) =
                worst.ok_or_else(|| validation("Empty clearance batch"))?;
            let pairs = req
                .pairs
                .iter()
                .map(|&[a, b]| [&req.names[a], &req.names[b]])
                .collect::<Vec<_>>();
            Ok(
                json!({"pairs":pairs,"gpu":gpu_meshes,"worst_frame":frame,"worst_pair":pair,"worst_state":state,"min_distance_mm":signed.max(0.),"failing_frames":failing,"results":rows}),
            )
        })
    })
}
