//! Edits layered over an immutable file, so that adding a node to a scene
//! costs the node and not another copy of every mesh in it.
//!
//! The maps are persistent: a revision and its successor share everything the
//! edit did not touch. Added blocks get positions past any real file offset;
//! [`crate::Blend::compacted`] writes them where Blender expects them.

use crate::Block;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// First position of an added block. No file is this long.
pub(crate) const VIRTUAL: usize = 1 << 62;

/// Block addresses and positions are already well spread; mix them once.
#[derive(Default)]
pub(crate) struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, v: u64) {
        let x = (self.0 ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = x ^ (x >> 32);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
}

type Map<K, V> = im::HashMap<K, V, BuildHasherDefault<AddressHasher>>;
type Set<K> = im::HashSet<K, BuildHasherDefault<AddressHasher>>;

pub(crate) struct Added {
    pub block: Block,
    /// Position of the owning ID; its own for an ID.
    pub owner: usize,
    pub payload: Vec<u8>,
}

#[derive(Clone, Default)]
pub(crate) struct Overlay {
    /// Replaced payloads of equal length, by block position.
    pub patches: Map<usize, Arc<Vec<u8>>>,
    pub added: im::OrdMap<usize, Arc<Added>>,
    pub ids: Map<u64, usize>,
    pub data: Map<u64, usize>,
    /// Positions of file blocks that no longer exist.
    pub removed: Set<usize>,
}

/// A block an edit appends: to the data of `owner`, or as a new ID.
pub struct AddedBlock {
    pub owner: Option<u64>,
    pub block: Block,
    pub payload: Vec<u8>,
}

/// What one edit does to a file.
#[derive(Default)]
pub struct Delta {
    pub patches: Vec<(usize, Vec<u8>)>,
    pub added: Vec<AddedBlock>,
    /// Owning ID and block address. Removing an ID removes its data.
    pub removed: Vec<(u64, u64)>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.patches.is_empty() && self.added.is_empty() && self.removed.is_empty()
    }
}

impl Overlay {
    pub fn structural(&self) -> bool {
        !self.added.is_empty() || !self.removed.is_empty()
    }

    pub fn is_empty(&self) -> bool {
        self.patches.is_empty() && !self.structural()
    }

    pub fn push(&mut self, mut block: Block, owner: Option<usize>, payload: Vec<u8>) {
        let start = self.added.get_max().map_or(VIRTUAL, |(last, _)| last + 1);
        block.start = start;
        if owner.is_some() {
            self.data.insert(block.old, start);
        } else {
            self.ids.insert(block.old, start);
        }
        self.added.insert(
            start,
            Arc::new(Added {
                block,
                owner: owner.unwrap_or(start),
                payload,
            }),
        );
    }

    pub fn remove(&mut self, start: usize) {
        self.patches.remove(&start);
        if start < VIRTUAL {
            self.removed.insert(start);
            return;
        }
        if let Some(gone) = self.added.remove(&start) {
            let map = if gone.owner == start {
                &mut self.ids
            } else {
                &mut self.data
            };
            map.remove(&gone.block.old);
        }
    }

    pub fn remove_data_of(&mut self, owner: usize) {
        let gone: Vec<usize> = self
            .added
            .iter()
            .filter(|(start, a)| a.owner == owner && **start != owner)
            .map(|(start, _)| *start)
            .collect();
        gone.into_iter().for_each(|start| self.remove(start));
    }
}
