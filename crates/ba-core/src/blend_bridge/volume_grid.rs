//! Bind authored Blender Volume objects to OpenVDB grids for Cycles.
//!
//! A BAVDB002 asset travels in the ordinary content-addressed asset index, so
//! render-view projection keeps it without adding synthetic BSG entities. The
//! worker parses it after shader creation and owns the Cycles volume actors.

use ba_blend::{
    Blend, Value,
    material::Material,
    scene::{Object, ObjectType},
};
use ba_scene_graph::{H, Scene};
use std::{
    collections::HashSet,
    io::Read,
    path::{Component, Path},
};

const MAX_VDB: usize = 128 << 20;
const MAX_NAME: usize = 1024;
const MAX_VELOCITY_GRID: usize = 256;
const MAX_GRID_BYTES: usize = 256 << 20;
const MAX_GRID_OBJECTS: usize = 1024;

/// Local Blender node-tree identities survive edits to individual sockets.
/// Distinct material datablocks may have byte-identical volume graphs.
pub(super) fn binding(scene: &Scene, tree: u64) -> H {
    let mut hash = blake3::Hasher::new();
    hash.update(b"ba-blend/volume-tree");
    hash.update(&scene.scene_id);
    hash.update(&tree.to_le_bytes());
    *hash.finalize().as_bytes()
}

fn grid_budget<'a>(assets: impl Iterator<Item = &'a Vec<u8>>) -> (usize, usize) {
    assets
        .filter(|b| b.starts_with(b"BAVDB002") || b.starts_with(b"BAVDB001"))
        .fold(
            (MAX_GRID_OBJECTS, MAX_GRID_BYTES),
            |(slots, bytes), asset| (slots.saturating_sub(1), bytes.saturating_sub(asset.len())),
        )
}

fn active_members(blend: &Blend<'_>) -> Option<HashSet<u64>> {
    let source = blend
        .ids("GLOB")
        .next()
        .and_then(|v| v.follow("curscene"))
        .filter(|v| v.ty() == "Scene")
        .or_else(|| blend.ids("SC").next());
    source.and_then(super::super::members)
}

fn shares_material(blend: &Blend<'_>, o: &Object, m: &Material) -> bool {
    if let Some(slot) = o.material_slots.first() {
        return slot.material == m.old;
    }
    if o.data == 0 {
        return false;
    }
    let Some(vol) = blend.get(o.data).filter(|v| v.ty() == "Volume") else {
        return false;
    };
    let count = vol.int("totcol");
    if !(1..=4096).contains(&count) {
        return false;
    }
    // Blender renders only the first material on a Volume.
    vol.pointers("mat").next() == Some(m.old)
}

fn finite_field(vol: Value<'_>, name: &str, default: f32) -> Option<f32> {
    let value = if vol.field(name).is_some() {
        vol.float(name)
    } else {
        default
    };
    (value.is_finite() && value.abs() <= 1e10).then_some(value)
}

fn packed(vol: Value<'_>) -> Option<Vec<u8>> {
    let pf = vol.follow("packedfile")?;
    if pf.ty() != "PackedFile" {
        return None;
    }
    let size = usize::try_from(pf.int("size")).ok()?;
    if size == 0 || size > MAX_VDB {
        return None;
    }
    Some(pf.data("data")?.get(..size)?.to_vec())
}

fn relative(base: &Path, name: &str) -> Option<Vec<u8>> {
    if name.is_empty() {
        return None;
    }
    let relative = Path::new(name.strip_prefix("//").unwrap_or(name));
    if !relative
        .components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return None;
    }
    let root = base.canonicalize().ok()?;
    let path = root.join(relative).canonicalize().ok()?;
    if !path.starts_with(&root) || !path.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take((MAX_VDB as u64) + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.is_empty() || bytes.len() > MAX_VDB {
        return None;
    }
    Some(bytes)
}

fn volume_bytes(base: &Path, vol: Value<'_>) -> Option<Vec<u8>> {
    if vol.int("is_sequence") != 0 {
        return None;
    }
    let bytes = if vol.ptr("packedfile") != 0 {
        packed(vol)?
    } else {
        relative(base, vol.string("filepath"))?
    };
    if bytes.len() < 8 || !bytes.starts_with(b" BDV") {
        return None;
    }
    Some(bytes)
}

struct GridData {
    bytes: Vec<u8>,
    object_space: bool,
    precision: u32,
    clipping: f32,
    step_size: f32,
    velocity_scale: f32,
    velocity_unit: u32,
    velocity_grid: String,
}

fn volume_data(base: &Path, vol: Value<'_>) -> Option<GridData> {
    let bytes = volume_bytes(base, vol)?;
    let clipping = finite_field(vol, "render.clipping", 0.001)?;
    let step_size = finite_field(vol, "render.step_size", 0.0)?;
    if clipping < 0.0 || step_size < 0.0 {
        return None;
    }
    let precision = vol.int("render.precision");
    if !(0..=2).contains(&precision) {
        return None;
    }
    let space = vol.int("render.space");
    if !(0..=1).contains(&space) {
        return None;
    }
    let velocity_scale = finite_field(vol, "velocity_scale", 1.0)?;
    let velocity_unit = vol.int("velocity_unit");
    if !(0..=1).contains(&velocity_unit) {
        return None;
    }
    let velocity_grid = vol.string("velocity_grid");
    if velocity_grid.len() > MAX_VELOCITY_GRID {
        return None;
    }
    Some(GridData {
        bytes,
        object_space: space == 0,
        precision: precision as u32,
        clipping,
        step_size,
        velocity_scale,
        velocity_unit: velocity_unit as u32,
        velocity_grid: velocity_grid.to_owned(),
    })
}

fn put_f32(out: &mut Vec<u8>, value: f32) -> Option<()> {
    if !value.is_finite() || value.abs() > 1e10 {
        return None;
    }
    let bits = if value == 0.0 { 0u32 } else { value.to_bits() };
    out.extend_from_slice(&bits.to_le_bytes());
    Some(())
}

fn put_text(out: &mut Vec<u8>, text: &str) -> Option<()> {
    if text.len() > 4096 {
        return None;
    }
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    Some(())
}

fn encode(
    data: &GridData,
    name: &str,
    transform: [f32; 12],
    visibility: u32,
    binding_key: H,
) -> Option<Vec<u8>> {
    if name.is_empty() || name.len() > MAX_NAME || data.velocity_grid.len() > MAX_VELOCITY_GRID {
        return None;
    }
    let flags: u32 = if data.object_space { 1 } else { 0 };
    let mut out = Vec::with_capacity(
        116 + 8 + name.len() + 8 + data.velocity_grid.len() + 4 + data.bytes.len(),
    );
    out.extend_from_slice(b"BAVDB002");
    out.extend_from_slice(&binding_key);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&data.precision.to_le_bytes());
    put_f32(&mut out, data.clipping)?;
    put_f32(&mut out, data.step_size)?;
    put_f32(&mut out, data.velocity_scale)?;
    out.extend_from_slice(&data.velocity_unit.to_le_bytes());
    out.extend_from_slice(&visibility.to_le_bytes());
    for value in transform {
        put_f32(&mut out, value)?;
    }
    put_text(&mut out, name)?;
    put_text(&mut out, &data.velocity_grid)?;
    out.extend_from_slice(&(data.bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&data.bytes);
    Some(out)
}

/// Attach every authored Volume object in the active scene that uses `m`.
/// Unsupported volume sources are skipped without failing the whole import.
pub(super) fn import(
    blend: &Blend<'_>,
    m: &Material,
    scene: &mut Scene,
    base: &Path,
    binding_key: H,
) -> anyhow::Result<()> {
    if binding_key == [0; 32] {
        return Ok(());
    }
    if blend.ids("VO").next().is_none() {
        return Ok(());
    }
    let Some(membership) = active_members(blend) else {
        return Ok(());
    };
    let (mut slots, mut remaining) = grid_budget(scene.assets.0.values());
    for object in blend.objects() {
        if object.ty != ObjectType::Volume || object.data == 0 {
            continue;
        }
        if !shares_material(blend, &object, m) {
            continue;
        }
        if !membership.contains(&object.old) {
            continue;
        }
        let Some(vol) = blend.get(object.data).filter(|v| v.ty() == "Volume") else {
            continue;
        };
        if slots == 0 || remaining == 0 {
            break;
        }
        let Some(data) = volume_data(base, vol) else {
            continue;
        };
        let visibility = super::super::visibility(&object);
        let transform = super::super::world_transform(&object);
        if visibility == 0 || super::super::matrix(transform).determinant().abs() <= 1e-12 {
            continue;
        }
        let Some(bytes) = encode(&data, &object.name, transform, visibility, binding_key) else {
            continue;
        };
        if bytes.len() > remaining {
            continue;
        }
        remaining -= bytes.len();
        slots -= 1;
        // Directory keys identify actors, not payloads. The arena still
        // hashes and verifies the complete bytes independently.
        let id = super::super::key(scene.scene_id, b"VDB", object.old);
        scene.assets.0.insert(id, bytes);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_budget_is_shared_and_excludes_images() {
        let mut assets = vec![vec![1; 12]; 300];
        assert_eq!(grid_budget(assets.iter()), (1024, 256 << 20));
        assets.extend([b"BAVDB001".to_vec(), b"BAVDB002".to_vec()]);
        assert_eq!(grid_budget(assets.iter()), (1022, (256 << 20) - 16));
    }

    #[test]
    fn identical_shaders_on_different_trees_have_distinct_bindings() {
        let mut scene = Scene::default();
        let key = binding(&scene, 23);
        assert_ne!(key, binding(&scene, 24));
        scene
            .materials
            .insert([1; 16], ba_scene_graph::MaterialGraph::principled([0.1; 3]));
        assert_eq!(key, binding(&scene, 23));
    }
}
