//! Data-blocks computed by an installed host evaluator instead of stored keys.
//!
//! An object opts in with a [`BINDING_KEY`] byte property. The engine then asks
//! the evaluator to refresh the data it owns whenever the scene frame changes
//! or staged edits are flushed, and to sample deformed points inside an open
//! shutter. The binding travels with the document, so a saved file, a render
//! replica and an undo step all resolve to the same data.
use super::{NativeEngine, Result, ShimError};
use ba_blend::{Blend, Value};
use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
};

/// Byte ID property on an object that owns evaluated data.
pub const BINDING_KEY: &str = "ba_actor";

/// Byte ID property on a Scene storing packed `BAEXTM01` extension provenance.
pub const EXT_META_KEY: &str = "ba_extensions";

/// Deformed points per object address: mesh vertices or curve control points.
pub type DeformSample = HashMap<u64, Arc<Vec<[f32; 3]>>>;

pub trait FrameEvaluator: Send + Sync {
    /// Bring every bound object's data up to date with the engine's current
    /// frame. Must leave the document untouched when nothing is stale.
    fn apply(&self, engine: &mut NativeEngine) -> Result<()>;
    /// Points of every bound object's data at each of `frames`, the times of one exposure.
    fn sample(&self, blend: &Blend<'_>, frames: &[f32]) -> Result<Vec<DeformSample>>;
    /// Persist self-describing extension provenance metadata into the Scene's
    /// `ba_extensions` IDProperty before saving. Must be a no-op when unchanged.
    fn sync_metadata(&self, _engine: &mut NativeEngine) -> Result<()> {
        Ok(())
    }
    /// Points of only the bound objects that own any address in `targets`, at
    /// each of `frames`. Unrelated bound objects are not evaluated.
    fn sample_targets(
        &self,
        blend: &Blend<'_>,
        targets: &[u64],
        frames: &[f32],
    ) -> Result<Vec<DeformSample>> {
        let _ = targets;
        self.sample(blend, frames)
    }
}

static EVALUATOR: OnceLock<&'static dyn FrameEvaluator> = OnceLock::new();

/// Install the process-wide evaluator. Later calls keep the first one.
pub fn install(evaluator: &'static dyn FrameEvaluator) {
    let _ = EVALUATOR.set(evaluator);
}

fn installed() -> Result<&'static dyn FrameEvaluator> {
    EVALUATOR.get().copied().ok_or_else(|| {
        ShimError::invalid("the scene has bound extension data but this process hosts no extensions")
    })
}

fn idprop_bytes<'a>(record: Value<'a>, key: &str) -> Option<&'a [u8]> {
    ["id.system_properties", "id.properties"]
        .into_iter()
        .filter_map(|field| record.follow(field))
        .filter(|root| root.ty() == "IDProperty")
        .flat_map(|root| root.list("data.group"))
        .find(|item| item.string("name") == key)
        .and_then(|item| {
            let len = usize::try_from(item.int("len")).ok()?;
            item.data("data.pointer")?.get(..len)
        })
}

/// The binding bytes of one object record.
pub fn binding<'a>(object: Value<'a>) -> Option<&'a [u8]> {
    idprop_bytes(object, BINDING_KEY)
}

/// The packed `BAEXTM01` extension provenance bytes of one Scene record.
pub fn ext_meta<'a>(scene: Value<'a>) -> Option<&'a [u8]> {
    idprop_bytes(scene, EXT_META_KEY)
}

pub fn has_bindings(blend: &Blend<'_>) -> bool {
    blend.ids("OB").any(|object| binding(object).is_some())
}

/// Sample every bound object at each of `frames`, or nothing when the document has none.
pub(crate) fn sample(blend: &Blend<'_>, frames: &[f32]) -> Result<Vec<DeformSample>> {
    if has_bindings(blend) {
        installed()?.sample(blend, frames)
    } else {
        Ok(vec![DeformSample::new(); frames.len()])
    }
}

/// Sample only the bound objects owning any address in `targets` at each of `frames`.
pub(crate) fn sample_targets(
    blend: &Blend<'_>,
    targets: &[u64],
    frames: &[f32],
) -> Result<Vec<DeformSample>> {
    if targets.is_empty() || !has_bindings(blend) {
        Ok(vec![DeformSample::new(); frames.len()])
    } else {
        installed()?.sample_targets(blend, targets, frames)
    }
}

impl NativeEngine {
    /// Refresh bound data for the current frame. The author's revision is kept:
    /// the data is a function of the document and its frame.
    pub fn refresh_frame_data(&mut self) -> Result<()> {
        if self.frame_eval_active || !has_bindings(self.document()) {
            return Ok(());
        }
        let evaluator = installed()?;
        self.frame_eval_active = true;
        let outcome = self.defer_edit_no_flush(|engine| evaluator.apply(engine));
        self.frame_eval_active = false;
        outcome
    }

    /// Sync self-describing extension provenance into the Scene IDProperty when
    /// this document has bound extension data and an evaluator is installed.
    pub fn sync_frame_metadata(&mut self) -> Result<()> {
        if self.frame_eval_active || !has_bindings(self.document()) {
            return Ok(());
        }
        let Some(evaluator) = EVALUATOR.get().copied() else {
            return Ok(());
        };
        self.frame_eval_active = true;
        let outcome = evaluator.sync_metadata(self);
        self.frame_eval_active = false;
        outcome
    }
}