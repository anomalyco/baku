use super::{Armature, MAX_INFLUENCES, Report};
use crate::native_core_ops::support::shim;
use ba_core::dom::{Handle, NativeEngine};
use ba_core::engine_abi::CommandError;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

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
    engine: &NativeEngine,
    object: Handle,
    mesh: &ba_data_abi::blend::mesh::Mesh,
    skin: &[Binding],
    arms: &mut BTreeMap<String, Armature>,
    params: &Value,
    report: &mut Report<'_>,
) -> Result<Weights, CommandError> {
    if skin.is_empty() || mesh.positions.is_empty() {
        return Ok(Weights::default());
    }
    let names = engine.mesh_vertex_group_names(object).map_err(shim)?;
    Ok(gather(
        names,
        &mesh.weights,
        mesh.positions.len(),
        skin,
        arms,
        params,
        report,
    ))
}

// One pass over the weights each vertex stores, as (group, weight) pairs.
fn gather(
    names: Vec<String>,
    stored: &[Vec<(u32, f32)>],
    n: usize,
    skin: &[Binding],
    arms: &mut BTreeMap<String, Armature>,
    params: &Value,
    report: &mut Report<'_>,
) -> Weights {
    // Limit both dense work and sparse storage, and never diagnose partial sums.
    let count = names.len();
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
        return incomplete(report);
    }
    let deform: Vec<bool> = names
        .iter()
        .map(|name| {
            skin.iter().any(|bind| {
                arms.get(&bind.target)
                    .is_some_and(|arm| arm.deform.contains(name))
            })
        })
        .collect();
    let masking: Vec<bool> = names
        .iter()
        .map(|name| skin.iter().any(|bind| bind.mask == *name))
        .collect();
    // A mask is read at every vertex; the other groups only where stored.
    let mut masks: HashMap<usize, Vec<f32>> = (0..count)
        .filter(|&i| masking[i])
        .map(|i| (i, vec![0.; n]))
        .collect();
    let mut data = Weights {
        names,
        targets: vec![],
        rows: vec![vec![]; n],
    };
    let mut used = vec![false; count];
    let mut seen = vec![usize::MAX; count];
    let mut invalid = 0usize;
    let mut kept = 0usize;
    for (v, entries) in stored.iter().take(n).enumerate() {
        for &(group, w) in entries {
            let i = group as usize;
            // Of several entries for one group the first is the weight.
            if i >= count || std::mem::replace(&mut seen[i], v) == v {
                continue;
            }
            used[i] |= w.is_finite() && w > 0.;
            if let Some(mask) = masks.get_mut(&i) {
                mask[v] = w;
            }
            if !deform[i] {
                continue;
            }
            if !w.is_finite() || w < 0. {
                invalid += 1;
            } else if w > 0. {
                kept += 1;
                if kept.saturating_mul(skin.len()) > 8_000_000 {
                    return incomplete(report);
                }
                data.rows[v].push((i, w));
            }
        }
        let row = &mut data.rows[v];
        if !row.is_sorted_by_key(|&(i, _)| i) {
            row.sort_unstable_by_key(|&(i, _)| i);
        }
    }
    let unused: Vec<&str> = (0..count)
        .filter(|&i| !used[i])
        .map(|i| data.names[i].as_str())
        .collect();
    let other: Vec<&str> = (0..count)
        .filter(|&i| used[i] && !deform[i] && !masking[i])
        .map(|i| data.names[i].as_str())
        .collect();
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
        .unwrap_or(MAX_INFLUENCES) as usize;
    let mut out = Weights {
        names: data.names.clone(),
        rows: vec![vec![]; n],
        targets: vec![],
    };
    for bind in skin {
        let Some(arm) = arms.get_mut(&bind.target) else {
            continue;
        };
        let deform: Vec<_> = data
            .names
            .iter()
            .map(|name| arm.deform.contains(name))
            .collect();
        let mask = data
            .names
            .iter()
            .position(|name| *name == bind.mask)
            .and_then(|i| masks.get(&i))
            .map(Vec::as_slice);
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
    out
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

    #[test]
    fn stored_weights_are_gathered_in_one_pass() {
        let names: Vec<String> = ["Hip", "Spine", "Pin", "Mask", "Spare"]
            .map(String::from)
            .to_vec();
        let mut hip = Armature::default();
        hip.deform.extend(["Hip".to_owned(), "Spine".to_owned()]);
        let mut arms = BTreeMap::from([("Rig".to_owned(), hip)]);
        let skin = [Binding {
            target: "Rig".into(),
            modifier: "Armature".into(),
            mask: "Mask".into(),
            inverted: false,
            envelopes: false,
        }];
        let stored = vec![
            // Stored out of order, with a second entry for Hip and a group that does not exist.
            vec![(1, 0.5), (0, 0.5), (0, 9.), (7, 1.), (3, 1.)],
            vec![(0, f32::NAN), (1, -0.25), (2, 1.), (3, 0.5)],
            // Outside the mask, so its missing weights are no defect.
            vec![(2, 0.5)],
            vec![(3, 1.)],
        ];
        let mut hits = vec![];
        let mut report = Report {
            frame: 1,
            object: "Skin",
            hits: &mut hits,
        };
        let out = gather(names, &stored, 5, &skin, &mut arms, &json!({}), &mut report);
        assert_eq!(out.rows[0], vec![(0, 0.5), (1, 0.5)]);
        assert!(out.rows[1..].iter().all(Vec::is_empty));
        let kinds: Vec<_> = hits.iter().map(|hit| hit.key.kind.as_str()).collect();
        assert_eq!(
            kinds,
            ["rig_invalid_weight", "rig_unused_groups", "rig_unweighted"]
        );
        assert_eq!(hits[0].details["count"], 2);
        assert_eq!(
            (
                hits[1].details["non_deform"].clone(),
                hits[1].details["empty"].clone()
            ),
            (json!(["Pin"]), json!(["Spare"]))
        );
        // Vertices 1 and 3 are in the mask and hold no usable deform weight.
        assert_eq!(hits[2].details["vertices"], json!([1, 3]));
        assert_eq!(hits[2].details["modifier"], "Armature");
        assert!(arms["Rig"].weighted.contains("Hip") && !arms["Rig"].weighted.contains("Pin"));

        // A binding to an armature that was not read is passed over.
        let skin = [Binding {
            target: "Gone".into(),
            modifier: "Armature".into(),
            mask: String::new(),
            inverted: false,
            envelopes: false,
        }];
        hits.clear();
        let mut report = Report {
            frame: 1,
            object: "Skin",
            hits: &mut hits,
        };
        let out = gather(
            vec!["Hip".into()],
            &stored,
            4,
            &skin,
            &mut arms,
            &json!({}),
            &mut report,
        );
        assert_eq!(out.groups(), 0);
    }
}
