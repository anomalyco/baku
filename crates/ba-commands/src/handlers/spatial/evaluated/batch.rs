//! Capture once per (object, frame) on Blender's thread. Only owned mesh
//! snapshots reach Rayon; indexed collection preserves the caller's order.
use super::{Geometry, classify, measure, mesh, snapshot, unit_scale_cm, validation};
use crate::{CommandContext, handlers::asset::rna::R};
use ba_protocol::CommandError;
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
        if let Some(list) = p["pairs"].as_array() {
            if p.get("a").is_some() || p.get("b").is_some() || !(1..=64).contains(&list.len()) {
                return Err(validation("Pass a,b or 1–64 pairs, not both"));
            }
            for pair in list {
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
        } else if let Some(list) = p["frames"].as_array() {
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
            while cursor < frames.len() {
                // Bound resident triangle/BVH storage even on long, dense shots.
                let mut samples = Vec::new();
                let mut elements = 0;
                for &f in frames[cursor..].iter().take(36) {
                    if req.frames.is_some() {
                        sweep.seek(f).map_err(validation)?;
                    }
                    let meshes = req
                        .names
                        .iter()
                        .map(|name| snapshot(scene, name))
                        .collect::<Result<Vec<_>, _>>()?;
                    elements += meshes
                        .iter()
                        .map(|m| m.points.len() + m.faces.len())
                        .sum::<usize>();
                    samples.push(Sample {
                        meshes,
                        mm: unit_scale_cm(scene) * 10.,
                    });
                    if elements >= 2_000_000 {
                        break;
                    }
                }
                let n = req.pairs.len();
                let results = (0..samples.len() * n)
                    .into_par_iter()
                    .map(|i| {
                        let s = &samples[i / n];
                        let [mut a, mut b] = req.pairs[i % n];
                        if req.names[a] > req.names[b] {
                            std::mem::swap(&mut a, &mut b);
                        }
                        let (d, _, _, hit) = measure(&s.meshes[a], &s.meshes[b]);
                        (d * s.mm, hit)
                    })
                    .collect::<Vec<_>>();
                for (i, (signed, hit)) in results.into_iter().enumerate() {
                    let f = frames[cursor + i / n];
                    let state = classify(signed, hit, contact, near)?;
                    if hit && !failing.contains(&f) {
                        failing.push(f);
                    }
                    if worst.is_none_or(|(d, h, _, _, _)| (hit || !h) && (hit != h || signed < d)) {
                        worst = Some((signed, hit, f, i % n, state));
                    }
                    rows.push(json!({"frame":f,"pair":i%n,"state":state,"signed_distance_mm":signed,"gap_mm":signed.max(0.)}));
                }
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
                json!({"pairs":pairs,"worst_frame":frame,"worst_pair":pair,"worst_state":state,"min_distance_mm":signed.max(0.),"failing_frames":failing,"results":rows}),
            )
        })
    })
}
