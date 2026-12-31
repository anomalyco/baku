//! Data-blocks computed by an installed host evaluator instead of stored keys.
//!
//! An object opts in with a [`BINDING_KEY`] byte property. The engine then asks
//! the evaluator to refresh the data it owns whenever the scene frame changes
//! or staged edits are flushed, and to sample deformed points inside an open
//! shutter. The binding travels with the document, so a saved file, a render
//! replica and an undo step all resolve to the same data.
use super::{NativeEngine, Result, ShimError};
use ba_data_abi::blend::{Blend, Value};
pub use super::nested::BoneSpec;
use glam::Mat4;
use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
};

/// Byte ID property on an object that owns evaluated data.
pub const BINDING_KEY: &str = "ba_actor";

/// Byte ID property on an armature object holding evaluated actor bones.
pub const ACTOR_BONES_KEY: &str = "ba_actor_bones";

/// Packed actor-bone override magic and version.
pub const ACTOR_BONES_MAGIC: &[u8; 4] = b"BAB1";
pub const ACTOR_BONES_VERSION: u32 = 1;

/// Byte ID property on a Scene storing packed `BAEXTM01` extension provenance.
pub const EXT_META_KEY: &str = "ba_extensions";

/// Deformed points per object address: mesh vertices or curve control points.
pub type DeformSample = HashMap<u64, Arc<Vec<[f32; 3]>>>;

/// Armature-space bone matrices keyed by bone name.
pub type BoneMatrices = HashMap<String, Mat4>;

/// Armature-space bone poses per armature object address.
pub type BoneSampleMap = HashMap<u64, Arc<BoneMatrices>>;

pub trait FrameEvaluator: Send + Sync {
    /// Bring every bound object's data up to date with the engine's current
    /// frame. Must leave the document untouched when nothing is stale.
    fn apply(&self, engine: &mut NativeEngine) -> Result<()>;
    /// Points of every bound object's data at each of `frames`, the times of one exposure.
    fn sample(&self, blend: &Blend<'_>, frames: &[f32]) -> Result<Vec<DeformSample>>;
    /// Armature-space bone poses of bound armatures at `frame`, in the axes
    /// given to `armature_put`. Empty when the evaluator has no override.
    fn sample_bones(&self, _blend: &Blend<'_>, _frame: f32) -> BoneSampleMap {
        BoneSampleMap::new()
    }
    /// Bone poses of only the armatures in `targets` at `frame`.
    fn sample_bones_for(
        &self,
        blend: &Blend<'_>,
        targets: &[u64],
        frame: f32,
    ) -> BoneSampleMap {
        let _ = targets;
        self.sample_bones(blend, frame)
    }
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

/// The packed `BAB1` actor-bone override bytes of one Object record.
pub fn actor_bones<'a>(object: Value<'a>) -> Option<&'a [u8]> {
    idprop_bytes(object, ACTOR_BONES_KEY)
}

/// Convert a 4x4 matrix to a row-major 3x4 affine (`BEV2 world_mat3x4` order).
pub fn mat4_to_row3x4(m: Mat4) -> [f32; 12] {
    let c = m.to_cols_array_2d();
    [
        c[0][0], c[1][0], c[2][0], c[3][0], c[0][1], c[1][1], c[2][1], c[3][1], c[0][2], c[1][2],
        c[2][2], c[3][2],
    ]
}

/// Convert a row-major 3x4 affine to a 4x4 matrix.
pub fn mat4_from_row3x4(a: [f32; 12]) -> Mat4 {
    Mat4::from_cols_array(&[
        a[0], a[4], a[8], 0.0, a[1], a[5], a[9], 0.0, a[2], a[6], a[10], 0.0, a[3], a[7], a[11],
        1.0,
    ])
}

/// Encode actor bones (`BAB1`, version 1): names and armature-space row-major
/// 3x4 matrices in little-endian order.
pub fn encode_actor_bones(bones: &[(String, [f32; 12])]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + bones.len() * 48);
    out.extend_from_slice(ACTOR_BONES_MAGIC);
    out.extend_from_slice(&ACTOR_BONES_VERSION.to_le_bytes());
    out.extend_from_slice(&(bones.len() as u32).to_le_bytes());
    for (name, matrix) in bones {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        for value in matrix {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out
}

/// Encode a bone-name map deterministically as `BAB1` bytes.
pub fn encode_bone_matrices(bones: &BoneMatrices) -> Vec<u8> {
    let mut names: Vec<&String> = bones.keys().collect();
    names.sort_unstable();
    let rows: Vec<(String, [f32; 12])> = names
        .into_iter()
        .map(|name| (name.clone(), mat4_to_row3x4(bones[name])))
        .collect();
    encode_actor_bones(&rows)
}

fn take_bytes<'a>(bytes: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = at
        .checked_add(n)
        .ok_or_else(|| ShimError::invalid("ba_actor_bones offset overflow"))?;
    let slice = bytes
        .get(*at..end)
        .ok_or_else(|| ShimError::invalid("truncated ba_actor_bones"))?;
    *at = end;
    Ok(slice)
}

/// Decode `BAB1` actor-bone override bytes to armature-space matrices.
pub fn decode_actor_bones(bytes: &[u8]) -> Result<BoneMatrices> {
    let mut at = 0usize;
    let header = take_bytes(bytes, &mut at, 12)?;
    if &header[..4] != ACTOR_BONES_MAGIC {
        return Err(ShimError::invalid("invalid ba_actor_bones magic"));
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if version != ACTOR_BONES_VERSION {
        return Err(ShimError::unsupported(format!(
            "unsupported ba_actor_bones version {version}"
        )));
    }
    let count = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    if count > bytes.len() / 16 {
        return Err(ShimError::invalid("invalid ba_actor_bones count"));
    }
    let mut out = HashMap::with_capacity(count);
    for _ in 0..count {
        let len = u32::from_le_bytes(take_bytes(bytes, &mut at, 4)?.try_into().unwrap()) as usize;
        let name = std::str::from_utf8(take_bytes(bytes, &mut at, len)?)
            .map_err(|_| ShimError::invalid("invalid ba_actor_bones name"))?
            .to_owned();
        let raw = take_bytes(bytes, &mut at, 48)?;
        let mut row = [0.0f32; 12];
        for (i, value) in row.iter_mut().enumerate() {
            *value = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        }
        if row.iter().any(|value| !value.is_finite()) {
            return Err(ShimError::invalid("non-finite ba_actor_bones matrix"));
        }
        if out.insert(name.clone(), mat4_from_row3x4(row)).is_some() {
            return Err(ShimError::invalid(format!(
                "duplicate ba_actor_bones bone {name:?}"
            )));
        }
    }
    if at != bytes.len() {
        return Err(ShimError::invalid("trailing bytes in ba_actor_bones"));
    }
    Ok(out)
}

fn evaluator_bones(
    blend: &Blend<'_>,
    targets: Option<&[u64]>,
    frame: f32,
) -> BoneSampleMap {
    if !frame.is_finite() || !has_bindings(blend) {
        return BoneSampleMap::new();
    }
    let Some(evaluator) = EVALUATOR.get().copied() else {
        return BoneSampleMap::new();
    };
    match targets {
        Some(targets) if !targets.is_empty() => evaluator.sample_bones_for(blend, targets, frame),
        Some(_) => BoneSampleMap::new(),
        None => evaluator.sample_bones(blend, frame),
    }
}

/// Sample evaluator-owned bone poses at `frame` for every bound armature.
pub fn sample_bones(blend: &Blend<'_>, frame: f32) -> BoneSampleMap {
    evaluator_bones(blend, None, frame)
}

/// Sample evaluator-owned bone poses at `frame` for the requested armatures.
pub fn sample_bones_for(blend: &Blend<'_>, targets: &[u64], frame: f32) -> BoneSampleMap {
    evaluator_bones(blend, Some(targets), frame)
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