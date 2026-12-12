//! Import material pointers as ordinary shader-node F-curves.
use super::super::material::tracks::{self, Source};
use super::{Arg, Input, R, Result, Value, index, items};
use std::collections::{HashMap, HashSet};

pub(super) fn pointer(channel: &Value) -> Option<&str> {
    channel
        .pointer("/target/extensions/KHR_animation_pointer/pointer")?
        .as_str()
}

struct Keys {
    times: Vec<f32>,
    values: Vec<f32>,
    width: usize,
    step: bool,
}
impl Keys {
    fn at(&self, t: f32, component: usize) -> f32 {
        let end = self.times.partition_point(|&v| v < t);
        let a = end.saturating_sub(1);
        let b = end.min(self.times.len() - 1);
        let from = self.values[a * self.width + component];
        if a == b || self.step && t < self.times[b] {
            return from;
        }
        let to = self.values[b * self.width + component];
        from + (to - from) * ((t - self.times[a]) / (self.times[b] - self.times[a]))
    }
}

pub(super) fn material(
    input: &Input,
    anim: &Value,
    mats: &[R],
    action: R,
    strip: R,
    fps: f32,
) -> Result<()> {
    let mut targets: HashMap<usize, HashMap<&str, &Value>> = HashMap::new();
    for c in items(&anim["channels"]) {
        let Some((id, path)) = pointer(c)
            .and_then(|s| s.strip_prefix("/materials/"))
            .and_then(|s| s.split_once('/'))
        else {
            continue;
        };
        let id = id
            .parse::<usize>()
            .map_err(|_| "invalid material pointer")?;
        let sampler = items(&anim["samplers"])
            .get(index(&c["sampler"])?)
            .ok_or("invalid pointer sampler")?;
        targets.entry(id).or_default().insert(path, sampler);
    }
    let mut ids = targets.keys().copied().collect::<Vec<_>>();
    ids.sort_unstable();
    for id in ids {
        let tree = mats
            .get(id)
            .ok_or("material pointer out of bounds")?
            .ptr("node_tree")?;
        let fields = tracks::bindings(tree);
        let mut keys = HashMap::new();
        for f in &fields {
            let Some(sampler) = targets[&id].get(f.path.as_str()) else {
                continue;
            };
            let times = input.floats(index(&sampler["input"])?, 1)?;
            let width = match f.source {
                Source::Base(..) => 4,
                Source::Color(_) | Source::Emission(_, _, false) => 3,
                Source::Transform(_, 0 | 2) => 2,
                _ => 1,
            };
            let mut values = input.floats(index(&sampler["output"])?, width)?;
            if sampler["interpolation"] == "CUBICSPLINE" {
                values = values
                    .chunks_exact(width * 3)
                    .flat_map(|v| v[width..2 * width].iter().copied())
                    .collect();
            }
            if times.is_empty()
                || times.len().checked_mul(width) != Some(values.len())
                || times.windows(2).any(|p| p[1] <= p[0])
            {
                return Err(format!("invalid animation keys for {}", f.path));
            }
            keys.insert(
                f.path.clone(),
                Keys {
                    times,
                    values,
                    width,
                    step: sampler["interpolation"] == "STEP",
                },
            );
        }
        if keys.is_empty() {
            continue;
        }
        let slot = action
            .ptr("slots")?
            .make("new", &[Arg::Str("NODETREE"), Arg::Str("Slot")])?;
        let bag = strip.ptr("channelbags")?.make("new", &[Arg::Ptr(slot)])?;
        let data = tree.call("animation_data_create", &[])?;
        if data.opt("action")?.is_none() {
            data.set_ptr("action", Some(action))?;
            data.set_ptr("action_slot", Some(slot))?;
        } else {
            let track = data.ptr("nla_tracks")?.make("new", &[])?;
            let strip = track.ptr("strips")?.make(
                "new",
                &[
                    Arg::Str(&action.string("name")?),
                    Arg::Num(1.),
                    Arg::Ptr(action),
                ],
            )?;
            strip.set_ptr("action_slot", Some(slot))?;
            track.set_bool("mute", true)?;
        }
        let mut seen = HashSet::new();
        for f in fields {
            let Some(k) = keys.get(&f.path) else { continue };
            let mut add = |socket: R, idx: usize, values: Vec<f32>| -> Result<()> {
                if !seen.insert((socket.0.to_bits(), idx)) {
                    return Ok(());
                }
                let node = socket.ptr("node")?;
                let dir = if socket.boolean("is_output")? {
                    "outputs"
                } else {
                    "inputs"
                };
                let identifier = socket.string("identifier")?;
                let i = node
                    .ptr(dir)?
                    .items()?
                    .iter()
                    .position(|s| s.string("identifier").is_ok_and(|id| id == identifier))
                    .ok_or("unknown socket")?;
                let path = format!(
                    "nodes[{}].{dir}[{i}].default_value",
                    serde_json::json!(node.string("name")?)
                );
                let curve = bag
                    .ptr("fcurves")?
                    .make("new", &[Arg::Str(&path), Arg::Num(idx as f64)])?;
                let points = curve.ptr("keyframe_points")?;
                points.exec("add", &[Arg::Num(k.times.len() as f64)])?;
                let mut co = k
                    .times
                    .iter()
                    .zip(values)
                    .flat_map(|(t, v)| [t * fps, v])
                    .collect::<Vec<_>>();
                points.put("co", &mut co)?;
                points.put_ints(
                    "interpolation",
                    &mut vec![i32::from(!k.step); k.times.len()],
                )?;
                curve.invoke("update")
            };
            let col = |i: usize| {
                k.values
                    .iter()
                    .skip(i)
                    .step_by(k.width)
                    .copied()
                    .collect::<Vec<f32>>()
            };
            match f.source {
                Source::Scalar(s, m) => add(s, 0, k.values.iter().map(|v| v / m).collect())?,
                Source::Inverse(s) => add(
                    s,
                    0,
                    k.values
                        .iter()
                        .map(|&v| if v > 0. { 1. / v } else { 0. })
                        .collect(),
                )?,
                Source::Complement(s) => add(s, 0, k.values.iter().map(|v| 1. - v).collect())?,
                Source::Color(s)
                | Source::Base(Some(s), _)
                | Source::Emission(Some(s), _, false) => {
                    for i in 0..3 {
                        add(s, i, col(i))?;
                    }
                }
                Source::Emission(_, Some(s), true) => add(s, 0, col(0))?,
                Source::Transform(n, i) => {
                    let inputs = n.ptr("inputs")?;
                    let socket = inputs
                        .named(["Location", "Rotation", "Scale"][i])?
                        .ok_or("missing mapping input")?;
                    if i == 0 {
                        let prefix = f
                            .path
                            .strip_suffix("offset")
                            .ok_or("invalid mapping path")?;
                        let scale = keys.get(&format!("{prefix}scale"));
                        let rotation = keys.get(&format!("{prefix}rotation"));
                        let sy = inputs
                            .named("Scale")?
                            .ok_or("no scale")?
                            .array("default_value")?[1];
                        let rz = inputs
                            .named("Rotation")?
                            .ok_or("no rotation")?
                            .array("default_value")?[2];
                        for component in 0..2 {
                            let values = k
                                .times
                                .iter()
                                .enumerate()
                                .map(|(j, &t)| {
                                    let scale = scale.map_or(sy, |k| k.at(t, 1));
                                    let angle = rotation.map_or(rz, |k| k.at(t, 0));
                                    if component == 0 {
                                        k.values[j * 2] + scale * angle.sin()
                                    } else {
                                        1. - k.values[j * 2 + 1] - scale * angle.cos()
                                    }
                                })
                                .collect();
                            add(socket, component, values)?;
                        }
                    } else if i == 1 {
                        add(socket, 2, col(0))?;
                    } else {
                        add(socket, 0, col(0))?;
                        add(socket, 1, col(1))?;
                    }
                }
                _ => (),
            }
            if let Source::Base(_, Some(s)) = f.source {
                add(s, 0, col(3))?;
            }
        }
    }
    Ok(())
}
