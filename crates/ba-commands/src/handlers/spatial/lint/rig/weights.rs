use super::{Armature, BTreeMap, BlenderEngine, R, Report, Value, json};
use crate::handlers::spatial::RIG_MAX_INFLUENCES;

#[derive(Default)]
pub(super) struct Weights {
    names: Vec<String>,
    targets: Vec<String>,
    rows: Vec<Vec<(usize, f32)>>,
}

impl Weights {
    pub fn groups(&self) -> usize {
        self.names.len() * self.targets.len()
    }
    pub fn attribution_budget(&self, faces: &[[usize; 3]]) -> bool {
        // A single dense, high-valence vertex may be visited by every face.
        let mut remaining = 16_000_000usize;
        for &v in faces.as_flattened() {
            let n = self.rows.get(v).map_or(0, Vec::len);
            if n > remaining {
                return false;
            }
            remaining -= n;
        }
        true
    }

    // Sum support across the entire face, independent of loop start.
    // Scratch is zero on entry and reset sparsely, never O(groups) per face.
    pub fn dominant(&self, face: [usize; 3], sums: &mut [f64]) -> Option<(&str, &str)> {
        if sums.is_empty() {
            return None;
        }
        let row = || face.iter().filter_map(|&v| self.rows.get(v)).flatten();
        for &(i, w) in row() {
            sums[i] += f64::from(w);
        }
        let mut best = (0., usize::MAX);
        for &(i, _) in row() {
            if sums[i] > best.0 || (sums[i] == best.0 && i < best.1) {
                best = (sums[i], i);
            }
            sums[i] = 0.;
        }
        let target = self.targets.get(best.1 / self.names.len())?;
        Some((target, &self.names[best.1 % self.names.len()]))
    }

    // Each target has its own namespace, even when two skeletons use
    // identically named groups. Repeated modifiers on one target add to
    // that target's support; normalization never crosses bindings.
    fn contribute(&self, arm: &mut Armature, mask: Option<&[f32]>, bind: &Binding, out: &mut Self) {
        let target = out
            .targets
            .iter()
            .position(|s| s == &bind.target)
            .unwrap_or_else(|| {
                out.targets.push(bind.target.clone());
                out.targets.len() - 1
            });
        let deform: Vec<_> = self.names.iter().map(|n| arm.deform.contains(n)).collect();
        let mut used = vec![false; self.names.len()];
        for (v, row) in self.rows.iter().enumerate() {
            let factor = bind.factor(mask, v);
            if factor <= 0. {
                continue;
            }
            let sum: f64 = row
                .iter()
                .filter(|(i, _)| deform[*i])
                .map(|(_, w)| f64::from(*w))
                .sum();
            if sum == 0. {
                continue;
            }
            for &(i, w) in row {
                if deform[i] {
                    used[i] = true;
                    out.rows[v].push((
                        target * self.names.len() + i,
                        (factor * f64::from(w) / sum) as f32,
                    ));
                }
            }
        }
        for (name, used) in self.names.iter().zip(used) {
            if used {
                arm.weighted.insert(name.clone());
            }
        }
    }
    fn audit(
        &self,
        limit: usize,
        deform: &[bool],
        active: impl Fn(usize) -> bool,
        envelopes: bool,
        report: &mut Report<'_>,
    ) {
        let mut empty = 0;
        let mut examples = vec![];
        let mut drift = 0;
        let mut worst = (0., 0, 0.);
        let mut excessive = 0;
        let mut peak = (limit, 0);
        for (v, row) in self.rows.iter().enumerate() {
            if !active(v) {
                continue;
            }
            let (mut sum, mut count) = (0f64, 0usize);
            for &(i, w) in row {
                if deform[i] {
                    sum += f64::from(w);
                    count += 1;
                }
            }
            if count == 0 {
                if envelopes {
                    continue;
                }
                empty += 1;
                if examples.len() < 10 {
                    examples.push(v);
                }
                continue;
            }
            let delta = (sum - 1.).abs();
            if delta > 0.02 {
                drift += 1;
                if delta > worst.0 {
                    worst = (delta, v, sum);
                }
            }
            if count > limit {
                excessive += 1;
                if count > peak.0 {
                    peak = (count, v);
                }
            }
        }
        if empty > 0 {
            report.issue(
                "rig_unweighted",
                true,
                empty as f64,
                "Paint positive weights for deform bones on the listed vertices.",
                json!({"count":empty,"vertices":examples}),
            );
        }
        if drift > 0 {
            report.issue(
                "rig_unnormalized",
                false,
                worst.0,
                "Normalize deform groups before export, even if viewport skinning normalizes them.",
                json!({"count":drift,"worst_vertex":worst.1,"weight_sum":worst.2,"tolerance":0.02}),
            );
        }
        if excessive > 0 {
            let mut row = self.rows[peak.1].clone();
            row.retain(|&(i, _)| deform[i]);
            row.sort_by(|a, b| b.1.total_cmp(&a.1));
            let groups: Vec<_> = row
                .iter()
                .take(8)
                .map(|&(i, w)| json!({"group":self.names[i],"weight":w}))
                .collect();
            report.issue(
                "rig_influences",
                false,
                peak.0 as f64,
                "Limit deform influences to the export budget, then normalize and recheck the pose.",
                json!({"count":excessive,"limit":limit,"worst_vertex":peak.1,"influences":peak.0,"top_groups":groups}),
            );
        }
    }
}

pub(super) struct Binding {
    pub target: String,
    pub modifier: String,
    pub mask: String,
    pub inverted: bool,
    pub envelopes: bool,
}

impl Binding {
    fn factor(&self, mask: Option<&[f32]>, v: usize) -> f64 {
        let Some(weights) = mask else {
            return 1.;
        };
        let w = f64::from(weights[v]);
        if !w.is_finite() {
            return 0.;
        }
        if self.inverted { 1. - w } else { w }
    }
}

pub(super) fn read(
    engine: &BlenderEngine,
    ob: R,
    n: usize,
    skin: &[Binding],
    arms: &mut BTreeMap<String, Armature>,
    params: &Value,
    report: &mut Report<'_>,
) -> Result<Weights, String> {
    if skin.is_empty() || n == 0 {
        return Ok(Weights::default());
    }
    let groups = ob.ptr("vertex_groups")?;
    // The existing bulk API reads one full column at a time. Limit both
    // dense work and sparse storage, and never diagnose partial sums.
    let count = groups.len()?;
    let incomplete = |report: &mut Report<'_>| {
        report.issue(
            "rig_weight_budget",
            false,
            1.,
            "Reduce unused groups or split this mesh; weight diagnostics and attribution were skipped.",
            json!({"vertices":n,"groups":count}),
        );
        Weights::default()
    };
    if skin.len() > 64
        || count > 1024
        || n.saturating_mul(count.max(1)).saturating_mul(skin.len()) > 64_000_000
        || n > 4_000_000
    {
        return Ok(incomplete(report));
    }
    let names = groups
        .items()?
        .into_iter()
        .map(|g| g.string("name"))
        .collect::<Result<Vec<_>, _>>()?;
    let column = |name: &str| {
        engine
            .vertex_group_weights(report.object, name, n)
            .map_err(|e| e.to_string())
    };
    let mut masks = std::collections::HashMap::new();
    let mut data = Weights {
        names,
        targets: vec![],
        rows: vec![vec![]; n],
    };
    let mut unused = vec![];
    let mut other = vec![];
    let mut invalid = 0;
    let mut stored = 0;
    for (i, name) in data.names.iter().enumerate() {
        let weights = column(name)?;
        let used = weights.iter().any(|&w| w.is_finite() && w > 0.);
        let deform = skin
            .iter()
            .any(|bind| arms[&bind.target].deform.contains(name));
        if skin.iter().any(|b| b.mask == *name) {
            masks.insert(name.as_str(), weights.clone());
        }
        if !used {
            unused.push(name.as_str());
        } else if !deform && !skin.iter().any(|b| b.mask == *name) {
            other.push(name.as_str());
        }
        if !deform {
            continue;
        }
        for (v, w) in weights.into_iter().enumerate() {
            if !w.is_finite() || w < 0. {
                invalid += 1;
            } else if w > 0. {
                stored += 1;
                if stored * skin.len() > 8_000_000 {
                    return Ok(incomplete(report));
                }
                data.rows[v].push((i, w));
            }
        }
    }
    if invalid > 0 {
        report.issue(
            "rig_invalid_weight",
            true,
            invalid as f64,
            "Replace negative or non-finite deform weights and normalize.",
            json!({"count":invalid}),
        );
    }
    if !other.is_empty() || !unused.is_empty() {
        let total = other.len() + unused.len();
        report.issue(
            "rig_unused_groups",
            false,
            total as f64,
            "Review non-deform groups for masks or other users before removing unused groups.",
            json!({"count":total,"non_deform":other.iter().take(10).collect::<Vec<_>>(),"empty":unused.iter().take(10).collect::<Vec<_>>()}),
        );
    }
    // A second armature is an independent normalization domain. A vertex
    // outside a modifier's mask doesn't need any weight for that armature.
    let limit = params["rig_max_influences"]
        .as_u64()
        .unwrap_or(RIG_MAX_INFLUENCES) as usize;
    let mut out = Weights {
        names: data.names.clone(),
        rows: vec![vec![]; n],
        targets: vec![],
    };
    for bind in skin {
        let arm = arms.get_mut(&bind.target).unwrap();
        let deform: Vec<_> = data
            .names
            .iter()
            .map(|name| arm.deform.contains(name))
            .collect();
        let mask = masks.get(bind.mask.as_str()).map(Vec::as_slice);
        let active = |v| bind.factor(mask, v) > 0.;
        data.contribute(arm, mask, bind, &mut out);
        let from = report.hits.len();
        data.audit(limit, &deform, active, bind.envelopes, report);
        for hit in &mut report.hits[from..] {
            hit.key.layer = Some(bind.modifier.clone());
            hit.details["modifier"] = json!(bind.modifier);
            hit.details["armature"] = json!(bind.target);
        }
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attribution_normalizes_within_each_active_mask() {
        let raw = Weights {
            names: vec!["same".into(), "helper".into()],
            rows: vec![vec![(0, 0.1), (1, 0.9)], vec![(0, 0.1)], vec![(0, 0.1)]],
            ..Default::default()
        };
        let mut out = Weights {
            names: raw.names.clone(),
            rows: vec![vec![]; 3],
            ..Default::default()
        };
        let mut a = Armature::default();
        a.deform.extend(raw.names.iter().cloned());
        let mut b = Armature::default();
        b.deform.insert("same".into());
        let mut bind = Binding {
            target: "A".into(),
            modifier: "m".into(),
            mask: "influence".into(),
            inverted: false,
            envelopes: false,
        };
        let mask = [0., 0.2, 0.4];
        raw.contribute(&mut a, Some(&mask), &bind, &mut out);
        bind.target = "B".into();
        bind.inverted = true;
        raw.contribute(&mut b, Some(&mask), &bind, &mut out);
        assert!(!a.weighted.contains("helper"));
        assert_eq!(out.rows[0], vec![(2, 1.)]);
        assert_eq!(out.rows[1], vec![(0, 0.2), (2, 0.8)]);
        assert_eq!(
            out.dominant([0, 1, 2], &mut vec![0.; out.groups()]),
            Some(("B", "same"))
        );
    }
}
