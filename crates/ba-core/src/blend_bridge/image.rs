//! Only bytes in the document or beside it may enter a renderer lease.
use anyhow::{Context, Result, ensure};
use ba_blend::Blend;
use ba_scene_graph::{AssetIndex, H, wire};
use std::{
    borrow::Cow,
    io::Read,
    path::{Component, Path},
};

const MAX_IMAGE: usize = 64 << 20;

/// Resolve a packed or document-relative image into a BSG1 asset.
pub fn texture(blend: &Blend<'_>, base: &Path, old: u64, assets: &mut AssetIndex) -> Result<H> {
    let image = blend
        .images()
        .find(|img| img.old == old)
        .context("missing image ID")?;
    let bytes = if let Some(packed) = image.packed_bytes(blend) {
        Cow::Borrowed(packed)
    } else {
        let relative = Path::new(image.path.strip_prefix("//").unwrap_or(&image.path));
        ensure!(
            relative
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
            "expected a document-relative image path"
        );
        let root = base.canonicalize()?;
        let path = root.join(relative).canonicalize()?;
        ensure!(
            path.starts_with(root) && path.is_file(),
            "image outside document"
        );
        let mut bytes = Vec::new();
        std::fs::File::open(path)?
            .take((MAX_IMAGE + 1) as u64)
            .read_to_end(&mut bytes)?;
        Cow::Owned(bytes)
    };
    ensure!(
        (33..=MAX_IMAGE).contains(&bytes.len())
            && (bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(b"#?RADIANCE\n")),
        "expected packed or relative PNG or Radiance image"
    );
    let hash = wire::slab_hash(13, 1, 1, bytes.len() as u64, &bytes);
    let id = hash[..16].try_into().unwrap();
    assets.0.entry(id).or_insert_with(|| bytes.into_owned());
    Ok(hash)
}
