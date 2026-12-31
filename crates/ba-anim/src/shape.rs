//! Blender shape-key preparation and evaluation.
//!
//! Relative keys add per-block deltas to the basis, optionally masked by a
//! vertex group; absolute keys interpolate key blocks by evaluation time.
//! Vertex-group masks are folded into the prepared deltas, so evaluation is a
//! single linear combination of fixed-size delta streams.

use anyhow::{Result, ensure};
use ba_data_abi::blend::mesh::Mesh;
use ba_data_abi::blend::shape::{KeyBlock, ShapeKeys};
use glam::Vec3;

const INTERP_LINEAR: i32 = 0;
const INTERP_CARDINAL: i32 = 1;
const INTERP_BSPLINE: i32 = 2;
const INTERP_CATMULL_ROM: i32 = 3;

/// Extract the shape keys attached to a mesh, or none when the mesh has no Key.
///
/// Delegates to the SDNA snapshot in ba-blend; Key.ctime stays in raw scene
/// frames (absolute evaluation divides by 100 to match KeyBlock.pos).
pub fn shape_keys(mesh: ba_data_abi::blend::Value<'_>) -> ba_data_abi::blend::Result<Option<ShapeKeys>> {
    ba_data_abi::blend::shape::shape_keys(mesh)
}

/// Prepared shape-key streams in mesh vertex order. There is one delta stream
/// per key block, including the basis block (whose delta is always zero).
pub struct Shapes {
    pub basis: Vec<Vec3>,
    pub deltas: Vec<Vec<Vec3>>,
}

fn slider_range(block: &KeyBlock) -> Result<(f32, f32)> {
    let min = block.slider_min;
    let mut max = block.slider_max;
    // Blender treats the pre-2.5 dummy range 0..0 as 0..1 on file load.
    if min == 0.0 && max == 0.0 {
        max = 1.0;
    }
    ensure!(
        min.is_finite() && max.is_finite() && min <= max,
        "invalid shape key slider range"
    );
    Ok((min, max))
}

fn group_weight(mesh: &Mesh, vertex: usize, group: u32) -> f32 {
    mesh.weights
        .get(vertex)
        .and_then(|entries| entries.iter().find(|&&(index, _)| index == group))
        .map_or(0.0, |&(_, weight)| weight)
}

/// Build the basis and one delta stream per key block.
///
/// Relative deltas are positions minus their block's relative reference and
/// are multiplied by the block's vertex-group weight when that group exists.
/// Absolute deltas are positions minus the basis; Blender's absolute evaluation
/// ignores vertex groups and mute flags.
pub fn prepare(keys: &ShapeKeys, mesh: &Mesh) -> Result<Shapes> {
    ensure!(!keys.blocks.is_empty(), "shape keys have no blocks");
    ensure!(
        keys.basis < keys.blocks.len(),
        "shape key basis index out of range"
    );
    ensure!(keys.time.is_finite(), "invalid shape time");
    let vertex_count = mesh.positions.len();
    for block in &keys.blocks {
        ensure!(
            block.positions.len() == vertex_count
                && block.positions.iter().flatten().all(|x| x.is_finite()),
            "shape key vertex count mismatch"
        );
    }
    let basis_positions = &keys.blocks[keys.basis].positions;
    let basis = basis_positions
        .iter()
        .copied()
        .map(Vec3::from_array)
        .collect();
    let block_count = keys.blocks.len();
    let mut deltas = Vec::with_capacity(block_count);
    if keys.relative {
        for (index, block) in keys.blocks.iter().enumerate() {
            if index == keys.basis {
                deltas.push(vec![Vec3::ZERO; vertex_count]);
                continue;
            }
            ensure!(
                block.relative < block_count,
                "shape key relative index out of range"
            );
            let reference = &keys.blocks[block.relative].positions;
            let group = if block.vertex_group.is_empty() {
                None
            } else {
                mesh.vertex_groups
                    .iter()
                    .position(|name| name == &block.vertex_group)
                    .and_then(|index| u32::try_from(index).ok())
            };
            let mut delta = Vec::with_capacity(vertex_count);
            for (vertex, &reference_position) in reference.iter().enumerate() {
                let mut d = Vec3::from_array(block.positions[vertex])
                    - Vec3::from_array(reference_position);
                if let Some(group) = group {
                    let weight = group_weight(mesh, vertex, group);
                    ensure!(weight.is_finite(), "invalid vertex group weight");
                    d *= weight;
                }
                delta.push(d);
            }
            deltas.push(delta);
        }
    } else {
        for block in &keys.blocks {
            let delta = block
                .positions
                .iter()
                .zip(basis_positions)
                .map(|(&position, &basis)| Vec3::from_array(position) - Vec3::from_array(basis))
                .collect();
            deltas.push(delta);
        }
    }
    ensure!(
        deltas.iter().flatten().all(|v| v.is_finite()),
        "shape delta overflow"
    );
    Ok(Shapes { basis, deltas })
}

fn curve_weights(t: f32, interpolation: i32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    match interpolation {
        INTERP_CARDINAL | INTERP_CATMULL_ROM => {
            let fc = if interpolation == INTERP_CARDINAL {
                0.71f32
            } else {
                0.5f32
            };
            [
                -fc * t3 + 2.0 * fc * t2 - fc * t,
                (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0,
                (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t,
                fc * t3 - fc * t2,
            ]
        }
        INTERP_BSPLINE => [
            -0.16666666f32 * t3 + 0.5 * t2 - 0.5 * t + 0.16666666,
            0.5 * t3 - t2 + 0.666_666_7,
            -0.5 * t3 + 0.5 * t2 + 0.5 * t + 0.16666666,
            0.16666666 * t3,
        ],
        _ => [0.0, 1.0 - t, t, 0.0],
    }
}

fn absolute_coefficients(keys: &ShapeKeys, time: f32) -> Result<Vec<f32>> {
    let block_count = keys.blocks.len();
    if block_count == 0 {
        return Ok(Vec::new());
    }
    ensure!(time.is_finite(), "shape key time is not finite");
    let mut order: Vec<usize> = (0..block_count).collect();
    for block in &keys.blocks {
        ensure!(
            block.position.is_finite(),
            "shape key position is not finite"
        );
        ensure!(
            (INTERP_LINEAR..=INTERP_CATMULL_ROM).contains(&block.interpolation),
            "invalid shape key interpolation"
        );
    }
    order.sort_by(|&a, &b| keys.blocks[a].position.total_cmp(&keys.blocks[b].position));
    let position = |index: usize| keys.blocks[index].position;
    let interpolation = |index: usize| keys.blocks[index].interpolation;
    let first = position(order[0]);
    let last = position(order[block_count - 1]);
    let mut eval_time = (time / 100.0).clamp(first, last);
    let mut out = vec![0.0f32; block_count];
    if block_count == 1 {
        out[order[0]] = 1.0;
        return Ok(out);
    }

    let initial = 2.min(block_count - 1);
    let mut t0 = order[0];
    let mut t1 = order[0];
    let mut t2 = order[1];
    let mut t3 = order[initial];
    let mut w0 = position(order[0]);
    let mut w1 = w0;
    let mut w2 = position(order[1]);
    let mut w3 = position(t3);
    let mut cursor = initial;
    for _ in 0..block_count + 4 {
        if w2 >= eval_time {
            break;
        }
        if cursor + 1 >= block_count {
            if w2 == w3 {
                break;
            }
        } else {
            cursor += 1;
        }
        t0 = t1;
        w0 = w1;
        t1 = t2;
        w1 = w2;
        t2 = t3;
        w2 = w3;
        t3 = order[cursor];
        w3 = position(t3);
    }
    let _ = w0;

    let bspline = interpolation(t1) == INTERP_BSPLINE || interpolation(t2) == INTERP_BSPLINE;
    if !bspline {
        if eval_time <= w1 {
            out[t1] = 1.0;
            return Ok(out);
        }
        if eval_time >= w2 {
            out[t2] = 1.0;
            return Ok(out);
        }
    } else if eval_time > w2 {
        eval_time = w2;
        t3 = t2;
    }
    let span = w2 - w1;
    let delta = if span == 0.0 {
        if !bspline {
            out[t2] = 1.0;
            return Ok(out);
        }
        0.0
    } else {
        (eval_time - w1) / span
    };
    let first_kind = interpolation(t1);
    let second_kind = interpolation(t2);
    let mut weights = curve_weights(delta, first_kind);
    if first_kind != second_kind {
        let other = curve_weights(delta, second_kind);
        for (weight, other) in weights.iter_mut().zip(other) {
            *weight += (other - *weight) * delta;
        }
    }
    for (target, weight) in [
        (t0, weights[0]),
        (t1, weights[1]),
        (t2, weights[2]),
        (t3, weights[3]),
    ] {
        out[target] += weight;
    }
    Ok(out)
}

/// Evaluate per-block influence coefficients for the current values and time.
///
/// Relative keys clamp each value to the block slider range (0..1 for the
/// legacy zero range), zero muted blocks and the basis, and ignore time.
/// Absolute keys ignore values and interpolate blocks at time (raw Key.ctime
/// units, divided by 100 to match KeyBlock.position).
pub fn coefficients(keys: &ShapeKeys, values: &[f32], time: f32) -> Result<Vec<f32>> {
    let block_count = keys.blocks.len();
    if block_count == 0 {
        return Ok(Vec::new());
    }
    if !keys.relative {
        return absolute_coefficients(keys, time);
    }
    ensure!(
        values.len() == block_count,
        "expected one shape key value per block"
    );
    ensure!(
        keys.basis < block_count,
        "shape key basis index out of range"
    );
    let mut out = vec![0.0f32; block_count];
    for (index, block) in keys.blocks.iter().enumerate() {
        if index == keys.basis || block.muted {
            continue;
        }
        let value = values[index];
        ensure!(value.is_finite(), "shape key value is not finite");
        let (min, max) = slider_range(block)?;
        out[index] = value.clamp(min, max);
    }
    Ok(out)
}

/// Combine the basis with the prepared deltas using per-block coefficients.
pub fn blend(shapes: &Shapes, coefficients: &[f32]) -> Result<Vec<Vec3>> {
    ensure!(
        coefficients.len() == shapes.deltas.len(),
        "expected one coefficient per shape key block"
    );
    let vertex_count = shapes.basis.len();
    let mut out = shapes.basis.clone();
    for (delta, &coefficient) in shapes.deltas.iter().zip(coefficients) {
        ensure!(
            delta.len() == vertex_count,
            "shape key delta length mismatch"
        );
        ensure!(
            coefficient.is_finite(),
            "shape key coefficient is not finite"
        );
        if coefficient == 0.0 {
            continue;
        }
        for (position, delta) in out.iter_mut().zip(delta) {
            *position += *delta * coefficient;
        }
    }
    ensure!(
        out.iter().all(|p| p.is_finite()),
        "invalid blended shape position"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_block(name: &str, positions: &[[f32; 3]]) -> KeyBlock {
        KeyBlock {
            name: name.to_owned(),
            positions: positions.to_vec(),
            relative: 0,
            value: 0.0,
            slider_min: 0.0,
            slider_max: 1.0,
            position: 0.0,
            interpolation: 0,
            muted: false,
            vertex_group: String::new(),
        }
    }

    fn keys(relative: bool, basis: usize, blocks: Vec<KeyBlock>) -> ShapeKeys {
        ShapeKeys {
            old: 0,
            name: "Key".to_owned(),
            relative,
            time: 0.0,
            basis,
            blocks,
        }
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }

    #[test]
    fn relative_blend_respects_slider_mute_and_basis() {
        let mut first = key_block("First", &[[2.0, 0.0, 0.0]]);
        first.slider_min = -1.0;
        first.slider_max = 0.5;
        let mut muted = key_block("Muted", &[[10.0, 0.0, 0.0]]);
        muted.muted = true;
        let mut k = keys(
            true,
            0,
            vec![key_block("Basis", &[[0.0, 0.0, 0.0]]), first, muted],
        );
        let mesh = Mesh {
            positions: vec![[0.0, 0.0, 0.0]],
            ..Mesh::default()
        };
        let shapes = prepare(&k, &mesh).unwrap();
        assert_eq!(shapes.deltas.len(), 3);
        assert_eq!(shapes.deltas[0][0], Vec3::ZERO);
        let weights = coefficients(&k, &[1.0, 4.0, 1.0], 0.0).unwrap();
        assert_eq!(weights, vec![0.0, 0.5, 0.0]);
        let blended = blend(&shapes, &weights).unwrap();
        assert_eq!(blended, vec![Vec3::new(1.0, 0.0, 0.0)]);
        assert!(coefficients(&k, &[1.0, 2.0], 0.0).is_err());
        k.blocks[1].slider_min = 2.0;
        assert!(coefficients(&k, &[1.0, 0.5, 1.0], 0.0).is_err());
    }

    #[test]
    fn relative_uses_reference_chain_and_vertex_group() {
        let chain = key_block("Chain", &[[4.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        let mut relative = key_block("Relative", &[[3.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
        relative.relative = 1;
        let k = keys(
            true,
            0,
            vec![
                key_block("Basis", &[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                chain,
                relative,
            ],
        );
        let mesh = Mesh {
            positions: vec![[0.0; 3]; 2],
            vertex_groups: vec!["Mask".to_owned()],
            weights: vec![vec![(0, 0.5)], vec![(0, 0.25)]],
            ..Mesh::default()
        };
        let shapes = prepare(&k, &mesh).unwrap();
        assert_eq!(shapes.deltas[1], vec![Vec3::new(4.0, 0.0, 0.0), Vec3::ZERO]);
        assert_eq!(
            shapes.deltas[2],
            vec![Vec3::new(-1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)]
        );
        let mut with_mask = k.clone();
        with_mask.blocks[2].vertex_group = "Mask".to_owned();
        let masked = prepare(&with_mask, &mesh).unwrap();
        assert_eq!(
            masked.deltas[2],
            vec![Vec3::new(-0.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0)]
        );
        with_mask.blocks[1].vertex_group = "Missing".to_owned();
        let unmasked = prepare(&with_mask, &mesh).unwrap();
        assert_eq!(
            unmasked.deltas[1],
            vec![Vec3::new(4.0, 0.0, 0.0), Vec3::ZERO]
        );
        with_mask.blocks[1].vertex_group = "Mask".to_owned();
        let masked = prepare(&with_mask, &mesh).unwrap();
        assert_eq!(masked.deltas[1], vec![Vec3::new(2.0, 0.0, 0.0), Vec3::ZERO]);
    }

    #[test]
    fn relative_flattens_vertex_group_weights() {
        let mut shaped = key_block("Masked", &[[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
        shaped.vertex_group = "Mask".to_owned();
        let k = keys(true, 0, vec![key_block("Basis", &[[0.0; 3]; 2]), shaped]);
        let mesh = Mesh {
            positions: vec![[0.0; 3]; 2],
            vertex_groups: vec!["Mask".to_owned()],
            weights: vec![vec![(0, 0.25)], vec![(0, 0.75)]],
            ..Mesh::default()
        };
        let shapes = prepare(&k, &mesh).unwrap();
        assert_eq!(
            shapes.deltas[1],
            vec![Vec3::new(0.5, 0.0, 0.0), Vec3::new(1.5, 0.0, 0.0)]
        );
        let coefficients = coefficients(&k, &[0.0, 2.0], 0.0).unwrap();
        assert_eq!(coefficients, vec![0.0, 1.0]);
        assert_eq!(
            blend(&shapes, &coefficients).unwrap(),
            vec![Vec3::new(0.5, 0.0, 0.0), Vec3::new(1.5, 0.0, 0.0)]
        );
    }

    #[test]
    fn absolute_linear_evaluates_time_in_ctime_units() {
        let mut middle = key_block("Middle", &[[10.0, 0.0, 0.0]]);
        middle.position = 1.0;
        let mut last = key_block("Last", &[[20.0, 0.0, 0.0]]);
        last.position = 2.0;
        let k = keys(
            false,
            0,
            vec![key_block("Basis", &[[0.0; 3]]), middle, last],
        );
        let mesh = Mesh {
            positions: vec![[0.0; 3]],
            ..Mesh::default()
        };
        let shapes = prepare(&k, &mesh).unwrap();
        assert_eq!(shapes.deltas[1], vec![Vec3::new(10.0, 0.0, 0.0)]);
        assert_eq!(shapes.deltas[2], vec![Vec3::new(20.0, 0.0, 0.0)]);
        let at_half = coefficients(&k, &[], 50.0).unwrap();
        assert_eq!(at_half, vec![0.5, 0.5, 0.0]);
        assert_eq!(
            blend(&shapes, &at_half).unwrap(),
            vec![Vec3::new(5.0, 0.0, 0.0)]
        );
        assert_eq!(coefficients(&k, &[], -10.0).unwrap(), vec![1.0, 0.0, 0.0]);
        assert_eq!(coefficients(&k, &[], 999.0).unwrap(), vec![0.0, 0.0, 1.0]);
        assert_eq!(coefficients(&k, &[], 150.0).unwrap(), vec![0.0, 0.5, 0.5]);
    }

    #[test]
    fn absolute_interpolation_modes_match_blender_weights() {
        let make = |kind: i32| {
            let mut blocks = vec![key_block("Basis", &[[0.0; 3]])];
            blocks[0].interpolation = kind;
            for (index, position) in [1.0f32, 2.0].into_iter().enumerate() {
                let mut block = key_block(
                    &format!("Key {index}"),
                    &[[(index as f32 + 1.0) * 10.0, 0.0, 0.0]],
                );
                block.position = position;
                block.interpolation = kind;
                blocks.push(block);
            }
            keys(false, 0, blocks)
        };
        let linear = coefficients(&make(INTERP_LINEAR), &[], 50.0).unwrap();
        assert_eq!(linear, vec![0.5, 0.5, 0.0]);

        let cardinal = coefficients(&make(INTERP_CARDINAL), &[], 50.0).unwrap();
        close(cardinal[0], 0.5);
        close(cardinal[1], 0.58875);
        close(cardinal[2], -0.08875);

        let bspline = coefficients(&make(INTERP_BSPLINE), &[], 50.0).unwrap();
        close(bspline[0], 0.5);
        close(bspline[1], 0.47916666);
        close(bspline[2], 0.02083333);

        let catmull = coefficients(&make(INTERP_CATMULL_ROM), &[], 50.0).unwrap();
        close(catmull[0], 0.5);
        close(catmull[1], 0.5625);
        close(catmull[2], -0.0625);
    }

    #[test]
    fn absolute_matches_blender_mixed_interpolation() {
        let mut first = key_block("Basis", &[[0.0; 3]]);
        first.interpolation = INTERP_LINEAR;
        let mut second = key_block("Second", &[[10.0, 0.0, 0.0]]);
        second.position = 1.0;
        second.interpolation = INTERP_CATMULL_ROM;
        let mut third = key_block("Third", &[[20.0, 0.0, 0.0]]);
        third.position = 2.0;
        third.interpolation = INTERP_LINEAR;
        let k = keys(false, 0, vec![first, second, third]);
        let mixed = coefficients(&k, &[], 50.0).unwrap();
        close(mixed[0], 0.5);
        close(mixed[1], 0.53125);
        close(mixed[2], -0.03125);
    }

    #[test]
    fn rejects_invalid_prepare_and_blend_inputs() {
        let k = keys(false, 0, vec![key_block("Basis", &[[0.0; 3]])]);
        let mesh = Mesh {
            positions: vec![[0.0; 3]],
            ..Mesh::default()
        };
        let shapes = prepare(&k, &mesh).unwrap();
        assert!(blend(&shapes, &[]).is_err());
        let bad = keys(false, 1, vec![key_block("Basis", &[[0.0; 3]])]);
        assert!(prepare(&bad, &mesh).is_err());
        let mismatched = Mesh {
            positions: vec![[0.0; 3]; 2],
            ..Mesh::default()
        };
        assert!(prepare(&k, &mismatched).is_err());
        let mut bad_relative = keys(
            true,
            0,
            vec![
                key_block("Basis", &[[0.0; 3]]),
                key_block("Bad", &[[1.0; 3]]),
            ],
        );
        bad_relative.blocks[1].relative = 7;
        let mesh1 = Mesh {
            positions: vec![[0.0; 3]],
            ..Mesh::default()
        };
        assert!(prepare(&bad_relative, &mesh1).is_err());
    }
}
