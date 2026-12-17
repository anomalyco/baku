use super::{Armature, BTreeMap, BlenderEngine, R, Report, Value, json};

#[derive(Default)]
pub(super) struct Weights {
    names: Vec<String>,
    rows: Vec<Vec<(usize, f32)>>,
}

impl Weights {
    pub fn groups(&self) -> usize {
        self.names.len()
    }

    // Sum support across the entire face, independent of loop start.
    // Scratch is zero on entry and reset sparsely, never O(groups) per face.
    pub fn dominant(&self, face: [usize; 3], sums: &mut [f64]) -> Option<&str> {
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
        self.names.get(best.1).map(String::as_str)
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
    if count > 1024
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
    let mut data = Weights {
        names,
        rows: vec![vec![]; n],
    };
    let mut unused = vec![];
    let mut other = vec![];
    let mut invalid = 0;
    let mut stored = 0;
    for (i, name) in data.names.iter().enumerate() {
        let weights = column(name)?;
        let mut deform = false;
        let used = weights.iter().any(|&w| w.is_finite() && w > 0.);
        for bind in skin {
            let arm = arms.get_mut(&bind.target).unwrap();
            if arm.deform.contains(name) {
                deform = true;
                if used {
                    arm.weighted.insert(name.clone());
                }
            }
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
                if stored > 8_000_000 {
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
    let limit = params["rig_max_influences"].as_u64().unwrap_or(4) as usize;
    for bind in skin {
        let arm = arms.get_mut(&bind.target).unwrap();
        arm.bound = true;
        let deform: Vec<_> = data
            .names
            .iter()
            .map(|name| arm.deform.contains(name))
            .collect();
        let mask = if !bind.mask.is_empty() && data.names.contains(&bind.mask) {
            Some(
                engine
                    .vertex_group_weights(report.object, &bind.mask, n)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let active = |v: usize| {
            mask.as_ref()
                .is_none_or(|w| if bind.inverted { w[v] < 1. } else { w[v] > 0. })
        };
        let from = report.hits.len();
        data.audit(limit, &deform, active, bind.envelopes, report);
        for hit in &mut report.hits[from..] {
            hit.key.layer = Some(bind.modifier.clone());
            hit.details["modifier"] = json!(bind.modifier);
            hit.details["armature"] = json!(bind.target);
        }
        if skin.len() == 1 && mask.is_some() {
            for (v, row) in data.rows.iter_mut().enumerate() {
                if !active(v) {
                    row.clear();
                }
            }
        }
    }
    Ok(data)
}
