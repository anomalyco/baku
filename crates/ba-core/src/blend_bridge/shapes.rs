//! Standalone shape-key evaluation at a saved frame.

use anyhow::{Context, Result, ensure};
use ba_anim::{action, binding, shape};
use ba_data_abi::blend::{Blend, mesh::Mesh};

/// Cached shape-key metadata and precomputed delta streams for one mesh
/// across an authored revision, avoiding per-frame `.blend` key-block decoding
/// and delta recomputation.
pub(super) struct PreparedShapes {
    #[allow(dead_code)]
    pub mesh_old: u64,
    pub key_old: u64,
    pub keys: ba_data_abi::blend::shape::ShapeKeys,
    pub shapes: shape::Shapes,
    pub vertex_count: usize,
}

impl PreparedShapes {
    pub(super) fn build(blend: &Blend<'_>, mesh: &Mesh) -> Result<Option<Self>> {
        let Some(mesh_value) = blend.get(mesh.old).filter(|v| v.ty() == "Mesh") else {
            return Ok(None);
        };
        let Some(keys) = shape::shape_keys(mesh_value).context("invalid shape key data")? else {
            return Ok(None);
        };
        let key_val = mesh_value
            .follow("key")
            .filter(|v| v.ty() == "Key")
            .context("missing shape key owner")?;
        let key_old = key_val.old();
        let shapes = shape::prepare(&keys, mesh)?;
        Ok(Some(Self {
            mesh_old: mesh.old,
            key_old,
            keys,
            shapes,
            vertex_count: mesh.positions.len(),
        }))
    }

    pub(super) fn evaluate(
        &self,
        blend: &Blend<'_>,
        frame: f32,
        cached_actions: Option<(&[ba_data_abi::blend::rig::Action], &ba_anim::fmodifier::Stacks)>,
    ) -> Result<Vec<[f32; 3]>> {
        ensure!(frame.is_finite(), "invalid shape key animation frame");
        let key = blend
            .get(self.key_old)
            .filter(|v| v.ty() == "Key")
            .context("missing shape key owner")?;
        let mut weights: Vec<f32> = self.keys.blocks.iter().map(|b| b.value).collect();
        let mut time = self.keys.time;
        if let Some(data) = action::anim_data(key) {
            let owned_actions;
            let (actions, stacks) = if let Some(pair) = cached_actions {
                pair
            } else {
                let acts: Vec<_> = blend.actions().collect();
                let st = ba_anim::fmodifier::stacks(blend, &acts);
                owned_actions = (acts, st);
                (owned_actions.0.as_slice(), &owned_actions.1)
            };
            let mut values =
                action::evaluate_with(&data, actions, frame, &action::Values::new(), stacks)?;
            if key.follow("adt").is_some_and(|a| a.ptr("drivers.first") != 0)
                && let Ok(drivers) = ba_anim::driver::Drivers::read_at(key, frame)
            {
                let mut driven = values.clone();
                if drivers.evaluate(frame, &mut driven).is_ok() {
                    values = driven;
                }
            }
            binding::apply_shapes(&values, &self.keys, &mut weights, &mut time)?;
        }
        let coefficients = shape::coefficients(&self.keys, &weights, time)?;
        ensure!(
            coefficients.len() == self.shapes.deltas.len(),
            "shape key coefficient count mismatch"
        );
        // Filter to non-zero active delta streams while preserving exact
        // block addition order for deterministic floating-point parity.
        let active: Vec<(f32, &[glam::Vec3])> = coefficients
            .iter()
            .zip(&self.shapes.deltas)
            .filter_map(|(&c, delta)| {
                if c == 0.0 {
                    None
                } else {
                    Some((c, delta.as_slice()))
                }
            })
            .collect();
        let n = self.shapes.basis.len();
        ensure!(n == self.vertex_count, "shape key result vertex count mismatch");
        let mut out = vec![[0.0f32; 3]; n];
        let basis = self.shapes.basis.as_slice();
        let workers = if n >= 32_768 {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .clamp(1, 16)
                .min(n / 16_384)
        } else {
            1
        };
        let eval_chunk = |start: usize, dst: &mut [[f32; 3]]| -> bool {
            let mut ok = true;
            for (i, slot) in dst.iter_mut().enumerate() {
                let v = start + i;
                let mut p = basis[v];
                for &(c, delta) in &active {
                    p += delta[v] * c;
                }
                if !p.is_finite() {
                    ok = false;
                }
                *slot = p.to_array();
            }
            ok
        };
        let all_finite = if workers <= 1 {
            eval_chunk(0, &mut out)
        } else {
            let chunk = n.div_ceil(workers);
            let active_ref = &active;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                let (first, rest) = out.split_at_mut(chunk);
                for (i, slice) in rest.chunks_mut(chunk).enumerate() {
                    let start = (i + 1) * chunk;
                    handles.push(scope.spawn(move || {
                        let mut ok = true;
                        for (j, slot) in slice.iter_mut().enumerate() {
                            let v = start + j;
                            let mut p = basis[v];
                            for &(c, delta) in active_ref {
                                p += delta[v] * c;
                            }
                            if !p.is_finite() {
                                ok = false;
                            }
                            *slot = p.to_array();
                        }
                        ok
                    }));
                }
                let mut ok = eval_chunk(0, first);
                for h in handles {
                    ok &= h.join().unwrap_or(false);
                }
                ok
            })
        };
        ensure!(all_finite, "invalid shape key result position");
        Ok(out)
    }
}

/// Evaluate a mesh's shape keys for `object_old` at `frame`, honoring
/// `Object.show_only_shape_key` (`OB_SHAPE_LOCK = 1`).
pub(super) fn positions_for_object(
    blend: &Blend<'_>,
    object_old: u64,
    mesh: &Mesh,
    frame: f32,
) -> Result<Vec<[f32; 3]>> {
    if let Some(ob) = blend.get(object_old).filter(|v| v.ty() == "Object")
        && ob.int("shapeflag") & 1 != 0
    {
        let mesh_value = blend
            .get(mesh.old)
            .filter(|v| v.ty() == "Mesh")
            .context("missing mesh for shape keys")?;
        let keys = shape::shape_keys(mesh_value)
            .context("invalid shape key data")?
            .context("mesh has no shape keys")?;
        let idx = usize::try_from((ob.int("shapenr") - 1).max(0)).unwrap_or(0);
        if let Some(block) = keys.blocks.get(idx)
            && block.positions.len() == mesh.positions.len()
        {
            return Ok(block.positions.clone());
        }
    }
    positions(blend, mesh, frame)
}

/// Evaluate a mesh's shape keys at `frame` and return vertex positions.
pub(super) fn positions(blend: &Blend<'_>, mesh: &Mesh, frame: f32) -> Result<Vec<[f32; 3]>> {
    ensure!(frame.is_finite(), "invalid shape key animation frame");
    let mesh_value = blend
        .get(mesh.old)
        .filter(|value| value.ty() == "Mesh")
        .context("missing mesh for shape keys")?;
    let keys = shape::shape_keys(mesh_value)
        .context("invalid shape key data")?
        .context("mesh has no shape keys")?;
    let key = mesh_value
        .follow("key")
        .filter(|value| value.ty() == "Key")
        .context("missing shape key owner")?;

    let prepared = shape::prepare(&keys, mesh)?;
    let mut weights: Vec<f32> = keys.blocks.iter().map(|block| block.value).collect();
    let mut time = keys.time;
    if let Some(data) = action::anim_data(key) {
        let actions: Vec<_> = blend.actions().collect();
        let stacks = ba_anim::fmodifier::stacks(blend, &actions);
        let mut values =
            action::evaluate_with(&data, &actions, frame, &action::Values::new(), &stacks)?;
        if key.follow("adt").is_some_and(|a| a.ptr("drivers.first") != 0)
            && let Ok(drivers) = ba_anim::driver::Drivers::read_at(key, frame)
        {
            let mut driven = values.clone();
            if drivers.evaluate(frame, &mut driven).is_ok() {
                values = driven;
            }
        }
        binding::apply_shapes(&values, &keys, &mut weights, &mut time)?;
    }
    let coefficients = shape::coefficients(&keys, &weights, time)?;
    let blended = shape::blend(&prepared, &coefficients)?;
    ensure!(
        blended.len() == mesh.positions.len(),
        "shape key result vertex count mismatch"
    );
    ensure!(
        blended.iter().all(|position| position.is_finite()),
        "invalid shape key result position"
    );
    Ok(blended.iter().map(|position| position.to_array()).collect())
}

/// Batch-evaluate a mesh's shape keys across `frames`, reading and preparing
/// the shape-key blocks and action/fmodifier tables once instead of per frame,
/// and reusing the previous blended buffer whenever coefficients are unchanged.
pub(super) fn positions_batch_for_object(
    blend: &Blend<'_>,
    object_old: u64,
    mesh: &Mesh,
    frames: &[f32],
) -> Result<Vec<Vec<[f32; 3]>>> {
    if frames.is_empty() {
        return Ok(Vec::new());
    }
    let mesh_value = blend
        .get(mesh.old)
        .filter(|value| value.ty() == "Mesh")
        .context("missing mesh for shape keys")?;
    let keys = shape::shape_keys(mesh_value)
        .context("invalid shape key data")?
        .context("mesh has no shape keys")?;
    if let Some(ob) = blend.get(object_old).filter(|v| v.ty() == "Object")
        && ob.int("shapeflag") & 1 != 0
    {
        let idx = usize::try_from((ob.int("shapenr") - 1).max(0)).unwrap_or(0);
        if let Some(block) = keys.blocks.get(idx)
            && block.positions.len() == mesh.positions.len()
        {
            return Ok(vec![block.positions.clone(); frames.len()]);
        }
    }
    let key = mesh_value
        .follow("key")
        .filter(|value| value.ty() == "Key")
        .context("missing shape key owner")?;
    let prepared = shape::prepare(&keys, mesh)?;
    let base_weights: Vec<f32> = keys.blocks.iter().map(|block| block.value).collect();
    let anim_data = action::anim_data(key);
    let (actions, stacks) = if anim_data.is_some() {
        let actions: Vec<_> = blend.actions().collect();
        let stacks = ba_anim::fmodifier::stacks(blend, &actions);
        (actions, Some(stacks))
    } else {
        (Vec::new(), None)
    };
    let has_drivers = key
        .follow("adt")
        .is_some_and(|a| a.ptr("drivers.first") != 0);
    let empty_values = action::Values::new();

    let mut out = Vec::with_capacity(frames.len());
    let mut prev_coeffs: Option<Vec<f32>> = None;
    let mut prev_pos: Option<Vec<[f32; 3]>> = None;
    for &frame in frames {
        ensure!(frame.is_finite(), "invalid shape key animation frame");
        let mut weights = base_weights.clone();
        let mut time = keys.time;
        if let (Some(data), Some(stacks)) = (&anim_data, &stacks) {
            let mut values = action::evaluate_with(data, &actions, frame, &empty_values, stacks)?;
            if has_drivers && let Ok(drivers) = ba_anim::driver::Drivers::read_at(key, frame) {
                let mut driven = values.clone();
                if drivers.evaluate(frame, &mut driven).is_ok() {
                    values = driven;
                }
            }
            binding::apply_shapes(&values, &keys, &mut weights, &mut time)?;
        }
        let coefficients = shape::coefficients(&keys, &weights, time)?;
        if let (Some(pc), Some(pp)) = (&prev_coeffs, &prev_pos)
            && *pc == coefficients
        {
            out.push(pp.clone());
            continue;
        }
        let blended = shape::blend(&prepared, &coefficients)?;
        ensure!(
            blended.len() == mesh.positions.len(),
            "shape key result vertex count mismatch"
        );
        ensure!(
            blended.iter().all(|position| position.is_finite()),
            "invalid shape key result position"
        );
        let pos: Vec<[f32; 3]> = blended.iter().map(|position| position.to_array()).collect();
        prev_coeffs = Some(coefficients);
        prev_pos = Some(pos.clone());
        out.push(pos);
    }
    Ok(out)
}
