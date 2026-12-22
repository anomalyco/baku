//! Standalone shape-key evaluation at a saved frame.

use anyhow::{Context, Result, ensure};
use ba_anim::{action, binding, shape};
use ba_blend::{Blend, mesh::Mesh};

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
