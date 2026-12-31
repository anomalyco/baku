//! MOD_smooth.cc: repeated edge-midpoint averaging with optional vertex mask.
use super::{Blend, Mesh, Object, stack_geometry};
use ba_data_abi::blend::Value;

const INVERT: i64 = 1 << 0;
const X: i64 = 1 << 1;
const Y: i64 = 1 << 2;
const Z: i64 = 1 << 3;

pub(super) fn apply(
    raw: Value<'_>,
    _owner: &Object,
    file: &Blend<'_>,
    mesh: &Mesh,
) -> Option<Mesh> {
    if raw.ty() != "SmoothModifierData" {
        return None;
    }
    let flag = raw.int("flag");
    if flag & !(INVERT | X | Y | Z) != 0 {
        return None;
    }
    let fac = raw.float("fac");
    let repeat = raw.int("repeat");
    if !fac.is_finite() || repeat < 0 {
        return None;
    }
    let mut output = mesh.clone();
    if fac == 0. || flag & (X | Y | Z) == 0 {
        return Some(output);
    }
    stack_geometry::edges(&mut output).ok()?;
    let n = output.positions.len();
    let group_name = raw.string("defgrp_name");
    let group = if group_name.is_empty() {
        None
    } else {
        output.vertex_groups.iter().position(|g| g == group_name)
    };
    let has_deform = file.get(output.old).is_some_and(|m| {
        m.ptr("dvert") != 0
            || m.array("vert_data.layers")
                .chain(m.array("vdata.layers"))
                .any(|l| l.int("type") == 2 && l.ptr("data") != 0)
    });
    let use_dverts = group.is_some() && has_deform;
    if use_dverts && output.weights.len() != n {
        return None;
    }
    let invert = flag & INVERT != 0;
    let weight = |v: usize| -> f32 {
        if !use_dverts {
            return 1.;
        }
        let Some(g) = group else { return 1. };
        let w = output.weights[v]
            .iter()
            .find(|w| w.0 as usize == g)
            .map_or(0., |w| w.1);
        if invert { 1. - w } else { w }
    };
    let edges: Vec<[i32; 2]> = output.edges.clone();
    let mut accum = vec![[0.0f32; 3]; n];
    let mut counts = vec![0u32; n];
    for _ in 0..repeat as usize {
        accum.fill([0.0; 3]);
        counts.fill(0);
        for &[a, b] in &edges {
            if a < 0 || b < 0 || a as usize >= n || b as usize >= n {
                return None;
            }
            let a = a as usize;
            let b = b as usize;
            let pa = output.positions[a];
            let pb = output.positions[b];
            let mid = [
                (pa[0] + pb[0]) * 0.5,
                (pa[1] + pb[1]) * 0.5,
                (pa[2] + pb[2]) * 0.5,
            ];
            for i in 0..3 {
                accum[a][i] += mid[i];
                accum[b][i] += mid[i];
            }
            counts[a] += 1;
            counts[b] += 1;
        }
        for v in 0..n {
            let avg = if counts[v] > 0 {
                let inv = 1.0 / counts[v] as f32;
                [accum[v][0] * inv, accum[v][1] * inv, accum[v][2] * inv]
            } else {
                [0.0; 3]
            };
            let f_vgroup = weight(v);
            if f_vgroup <= 0. {
                continue;
            }
            let f_new = f_vgroup * fac;
            let f_orig = 1.0 - f_new;
            let p = &mut output.positions[v];
            if flag & X != 0 {
                p[0] = f_orig * p[0] + f_new * avg[0];
            }
            if flag & Y != 0 {
                p[1] = f_orig * p[1] + f_new * avg[1];
            }
            if flag & Z != 0 {
                p[2] = f_orig * p[2] + f_new * avg[2];
            }
        }
    }
    output.normals.clear();
    output.custom_normals = None;
    Some(output)
}
