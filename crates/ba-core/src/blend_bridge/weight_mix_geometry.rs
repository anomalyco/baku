//! Blender 5.3 `MOD_weightvgmix.cc` evaluator (`WeightVGMixModifierData`).
use ba_data_abi::blend::{Blend, mesh::Mesh};

const INVERT_MASK: i64 = 1 << 0;
const NORMALIZE: i64 = 1 << 1;
const INVERT_A: i64 = 1 << 2;
const INVERT_B: i64 = 1 << 3;
const ZEROFLOOR: f32 = 1.0e-32;

fn mix_weight(w1: f32, mut w2: f32, mode: i64) -> f32 {
    match mode {
        1 => w2,
        2 => w1 + w2,
        3 => w1 - w2,
        4 => w1 * w2,
        5 => {
            if w2 < 0.0 && w2 > -ZEROFLOOR {
                w2 = -ZEROFLOOR;
            } else if (0.0..ZEROFLOOR).contains(&w2) {
                w2 = ZEROFLOOR;
            }
            w1 / w2
        }
        6 => (w1 - w2).abs(),
        7 => (w1 + w2) * 0.5,
        8 => w1.min(w2),
        9 => w1.max(w2),
        _ => w2,
    }
}

pub(super) fn apply(file: &Blend<'_>, old: u64, mesh: &Mesh) -> Option<Mesh> {
    let raw = file
        .get(old)
        .filter(|v| v.ty() == "WeightVGMixModifierData")?;
    if raw.ptr("mask_texture") != 0 {
        return None;
    }
    let name_a = raw.string("defgrp_name_a");
    if name_a.is_empty() || mesh.positions.is_empty() || mesh.vertex_groups.is_empty() {
        return Some(mesh.clone());
    }
    let Some(idx_a) = mesh
        .vertex_groups
        .iter()
        .position(|g| g == name_a)
        .and_then(|i| u32::try_from(i).ok())
    else {
        return Some(mesh.clone());
    };
    let name_b = raw.string("defgrp_name_b");
    let idx_b = if name_b.is_empty() {
        None
    } else {
        let Some(b) = mesh
            .vertex_groups
            .iter()
            .position(|g| g == name_b)
            .and_then(|i| u32::try_from(i).ok())
        else {
            return Some(mesh.clone());
        };
        Some(b)
    };

    let mix_set = raw.int("mix_set");
    let mix_mode = raw.int("mix_mode");
    let def_a = raw.float("default_weight_a");
    let def_b = raw.float("default_weight_b");
    let mask_const = raw.float("mask_constant");
    if !def_a.is_finite() || !def_b.is_finite() || !mask_const.is_finite() {
        return None;
    }
    let flag = raw.int("flag");
    let inv_mask = flag & INVERT_MASK != 0;
    let do_norm = flag & NORMALIZE != 0;
    let inv_a = flag & INVERT_A != 0;
    let inv_b = flag & INVERT_B != 0;

    let mask_name = raw.string("mask_defgrp_name");
    let idx_mask = if mask_name.is_empty() {
        None
    } else {
        mesh.vertex_groups
            .iter()
            .position(|g| g == mask_name)
            .and_then(|i| u32::try_from(i).ok())
    };

    let verts_num = mesh.positions.len();
    if mesh.weights.is_empty() && mix_set != 1 {
        return Some(mesh.clone());
    }
    let mut out = mesh.clone();
    if out.weights.len() != verts_num {
        out.weights.resize(verts_num, Vec::new());
    }

    let find_w = |list: &[(u32, f32)], idx: u32| -> Option<f32> {
        list.iter().find(|&&(g, _)| g == idx).map(|&(_, w)| w)
    };

    let mut selected = Vec::new();
    for (i, list) in out.weights.iter().enumerate() {
        let a = find_w(list, idx_a);
        let b = idx_b.and_then(|ib| find_w(list, ib));
        let keep = match mix_set {
            2 => a.is_some(),
            3 => b.is_some(),
            4 => a.is_some() || b.is_some(),
            5 => a.is_some() && b.is_some(),
            _ => true,
        };
        if keep {
            selected.push((i, a, b));
        }
    }
    if selected.is_empty() {
        return Some(out);
    }

    let mut final_w = Vec::with_capacity(selected.len());
    for &(vi, wa_opt, wb_opt) in &selected {
        let org = if inv_a {
            1.0 - wa_opt.unwrap_or(def_a)
        } else {
            wa_opt.unwrap_or(def_a)
        };
        let wb = if inv_b {
            1.0 - wb_opt.unwrap_or(def_b)
        } else {
            wb_opt.unwrap_or(def_b)
        };
        let nw = mix_weight(org, wb, mix_mode);
        let fac = if let Some(im) = idx_mask {
            let mw = find_w(&out.weights[vi], im).unwrap_or(0.0);
            let mw = if inv_mask { 1.0 - mw } else { mw };
            mw * mask_const
        } else if inv_mask {
            1.0 - mask_const
        } else {
            mask_const
        };
        // weightvg_do_mask: org_w[i] = new_w[i]*fac + org_w[i]*(1 - fac)
        final_w.push(nw * fac + org * (1.0 - fac));
    }

    let (min_w, norm_fac) = if do_norm {
        let mut mn = final_w[0];
        let mut mx = final_w[0];
        for &w in &final_w[1..] {
            mn = mn.min(w);
            mx = mx.max(w);
        }
        let range = mx - mn;
        if range.abs() > f32::EPSILON {
            (mn, 1.0 / range)
        } else {
            (0.0, 1.0)
        }
    } else {
        (0.0, 1.0)
    };

    for (&(vi, _, _), mut w) in selected.iter().zip(final_w) {
        if do_norm {
            w = (w - min_w) * norm_fac;
        }
        w = w.clamp(0.0, 1.0);
        if let Some(slot) = out.weights[vi].iter_mut().find(|(g, _)| *g == idx_a) {
            slot.1 = w;
        } else {
            out.weights[vi].push((idx_a, w));
        }
    }
    Some(out)
}
