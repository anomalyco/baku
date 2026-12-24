//! One triangle proxy per strand set and frame.
//!
//! Pose evaluation, attribute staging, the scene mesh and the strand record all
//! need the same ribbon. It is keyed by what it is made of, so every caller of
//! one lowering shares it, and so does the next frame when nothing moved.
use super::super::geometry::{color_bytes, lower};
use ba_blend::{Blend, mesh::Mesh};
use ba_scene_graph::{H, wire};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

pub(in crate::blend_bridge) struct Proxy {
    pub mesh: Mesh,
    /// Slab hashes of its positions and triangles, which bind strand keys to it.
    binding: OnceLock<Option<(H, H)>>,
}

impl Proxy {
    pub fn binding(&self) -> Option<(H, H)> {
        *self.binding.get_or_init(|| {
            let mesh = lower(&self.mesh, vec![[1; 16]]).ok()?;
            let positions = encode(mesh.positions.as_flattened(), color_bytes);
            let triangles = encode(mesh.indices.as_flattened(), u32::to_le_bytes);
            Some((
                wire::slab_hash(13, 7, 12, mesh.positions.len() as u64, &positions),
                wire::slab_hash(13, 9, 12, mesh.indices.len() as u64, &triangles),
            ))
        })
    }
}

pub(in crate::blend_bridge) fn encode<T: Copy>(values: &[T], bytes: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    let mut out = vec![0; values.len() * 4];
    for (dst, &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *dst = bytes(v);
    }
    out
}

#[derive(Default)]
struct Shared {
    lowering: u64,
    entries: Vec<(H, u64, Arc<Proxy>)>,
}

static SHARED: Mutex<Shared> = Mutex::new(Shared {
    lowering: 0,
    entries: Vec::new(),
});

/// A new lowering starts: let go of proxies the previous one did not use.
pub(in crate::blend_bridge) fn begin() {
    let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
    let last = shared.lowering;
    shared.entries.retain(|entry| entry.1 >= last);
    shared.lowering += 1;
}

pub(in crate::blend_bridge) fn get(file: &Blend<'_>, old: u64) -> Option<Arc<Proxy>> {
    let mut hash = blake3::Hasher::new();
    for part in ba_blend::strands::proxy_inputs(file, old)? {
        hash.update(&(part.len() as u64).to_le_bytes()).update(part);
    }
    let key: H = hash.finalize().into();
    {
        let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
        let now = shared.lowering;
        if let Some(entry) = shared.entries.iter_mut().find(|entry| entry.0 == key) {
            entry.1 = now;
            return Some(Arc::clone(&entry.2));
        }
    }
    let proxy = Arc::new(Proxy {
        mesh: ba_blend::strands::render_proxy(file, old)?,
        binding: OnceLock::new(),
    });
    let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
    let now = shared.lowering;
    shared.entries.push((key, now, Arc::clone(&proxy)));
    Some(proxy)
}
