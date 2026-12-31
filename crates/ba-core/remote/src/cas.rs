//! Session-scoped requests name BSG1 hashes, while the private slab cache
//! indexes raw BLAKE3 content. Keep the mapping private: no peer can request
//! an arbitrary blob.
use anyhow::{Result, bail, ensure};
use ba_scene_graph::{H, Validated, wire};
use ba_ui_rpc::live::{Call, Event};
use bytes::Bytes;
use futures_util::{StreamExt, TryStreamExt, stream};
use std::collections::HashMap;

const BUDGET: u64 = 256 << 20;

#[derive(Default)]
pub struct SlabCache {
    blobs: HashMap<[u8; 32], Vec<u8>>,
    index: HashMap<H, [u8; 32]>,
    used: u64,
}

impl SlabCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Verify the canonical descriptor before requesting any payload. A
    /// rollover reimports the current working set from local Bytes handles,
    /// never redownloading unchanged slabs just to evict old revisions.
    pub async fn fetch(
        &mut self,
        client: &crate::RemoteClient,
        revision: u64,
    ) -> Result<SlabScene> {
        let Event::Descriptor(descriptor) = client.call(Call::Slabs { revision }).await? else {
            bail!("expected BSG1 descriptor")
        };
        let (rev, root, entries) = wire::parse(&descriptor)?;
        ensure!(rev == revision, "wrong BSG1 revision");
        let size: u64 = entries.iter().map(|e| e.byte_len).sum();
        ensure!(size <= BUDGET, "scene exceeds cache budget");
        let index = &self.index;
        let missing = entries.iter().filter(|e| !index.contains_key(&e.hash));
        let downloaded = missing.clone().count();
        let added: u64 = missing.map(|e| e.byte_len).sum();
        // Pipeline independent requests, preserving descriptor order. Verify
        // lengths as each request completes, before buffering the next.
        let blobs = &self.blobs;
        let payloads = stream::iter(entries.iter())
            .map(|e| async move {
                let bytes = if let Some(hash) = index.get(&e.hash) {
                    let Some(cached) = blobs.get(hash) else {
                        bail!("missing cached BSG1 slab")
                    };
                    Bytes::from(cached.clone())
                } else {
                    let Event::Slab(data) = client
                        .call(Call::Fetch {
                            revision,
                            hash: e.hash,
                        })
                        .await?
                    else {
                        bail!("expected BSG1 slab")
                    };
                    Bytes::from(data)
                };
                ensure!(
                    bytes.len() as u64 == e.byte_len,
                    "incorrect BSG1 slab length"
                );
                Ok::<_, anyhow::Error>(bytes)
            })
            .buffered(8)
            .try_collect()
            .await?;
        let scene = SlabScene {
            downloaded,
            descriptor,
            root,
            payloads,
        };
        // Validate every digest, type and reference before cache admission.
        let scene = tokio::task::spawn_blocking(move || {
            scene.view()?;
            Ok::<_, anyhow::Error>(scene)
        })
        .await??;
        if self.used + added > BUDGET || self.index.len() + downloaded > wire::MAX_ENTRIES {
            *self = Self::new();
        }
        for (entry, bytes) in entries.iter().zip(&scene.payloads) {
            if let std::collections::hash_map::Entry::Vacant(slot) = self.index.entry(entry.hash) {
                let hash: [u8; 32] = *blake3::hash(bytes.as_ref()).as_bytes();
                self.blobs.insert(hash, bytes.to_vec());
                slot.insert(hash);
                self.used += entry.byte_len;
            }
        }
        Ok(scene)
    }
}

pub struct SlabScene {
    pub downloaded: usize,
    pub root: H,
    descriptor: Vec<u8>,
    payloads: Vec<Bytes>,
}
impl SlabScene {
    pub fn view(&self) -> Result<Validated<'_>> {
        Ok(Validated::new(
            &self.descriptor,
            self.payloads.iter().map(Bytes::as_ref),
        )?)
    }
}
