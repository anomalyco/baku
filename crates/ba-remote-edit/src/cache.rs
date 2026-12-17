//! Encoded frames can be shared across connections. Request generations cannot.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;

// Bound key and index overhead even for tiny frames.
const MAX_ENTRIES: usize = 1024;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub project_id: String,
    pub revision: u64,
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub format: u8,
}

struct Entry {
    stamp: u64,
    frame: (u32, u32, Bytes),
}

pub struct Cache {
    budget: usize,
    bytes: usize,
    clock: u64,
    entries: HashMap<Arc<Key>, Entry>,
    // One record per live key, oldest first. Hits don't copy paths or payloads.
    recency: BTreeMap<u64, Arc<Key>>,
}

impl Cache {
    pub fn new(budget: usize) -> Self {
        Self {
            budget,
            bytes: 0,
            clock: 0,
            entries: HashMap::new(),
            recency: BTreeMap::new(),
        }
    }

    pub(crate) fn contains(&self, key: &Key) -> bool {
        self.entries.contains_key(key)
    }

    pub fn get(&mut self, key: &Key) -> Option<(u32, u32, Bytes)> {
        let entry = self.entries.get_mut(key)?;
        let key = self.recency.remove(&entry.stamp)?;
        self.clock += 1;
        entry.stamp = self.clock;
        self.recency.insert(entry.stamp, key);
        Some(entry.frame.clone())
    }

    pub fn insert(&mut self, key: Key, value: (u32, u32, Bytes)) {
        let size = value.2.len();
        if self.budget == 0 || size > self.budget {
            return;
        }

        if let Some(old) = self.entries.remove(&key) {
            self.recency.remove(&old.stamp);
            self.bytes -= old.frame.2.len();
        }
        while self.bytes > self.budget - size || self.entries.len() >= MAX_ENTRIES {
            let (_, oldest) = self.recency.pop_first().expect("nonempty cache");
            let old = self.entries.remove(&oldest).expect("indexed frame");
            self.bytes -= old.frame.2.len();
        }

        self.clock += 1;
        let key = Arc::new(key);
        self.recency.insert(self.clock, Arc::clone(&key));
        self.entries.insert(
            key,
            Entry {
                stamp: self.clock,
                frame: value,
            },
        );
        self.bytes += size;
    }

    /// Encoded payload bytes held by the cache.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Connection-local high water marks. Zero denotes an unused slot.
#[derive(Default)]
pub struct Slots {
    latest: [AtomicU64; 2],
}

impl Slots {
    /// Only a strictly newer request can preempt work in the same slot.
    pub fn accept(&self, slot: u8, generation: u64) -> bool {
        self.latest
            .get(usize::from(slot))
            .is_some_and(|latest| latest.fetch_max(generation, Ordering::AcqRel) < generation)
    }

    pub fn current(&self, slot: u8, generation: u64) -> bool {
        generation != 0
            && self
                .latest
                .get(usize::from(slot))
                .is_some_and(|latest| latest.load(Ordering::Acquire) == generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(revision: u64) -> Key {
        Key {
            project_id: "project".into(),
            revision,
            path: "frame.png".into(),
            width: 320,
            height: 180,
            format: 1,
        }
    }

    fn frame(data: &'static [u8]) -> (u32, u32, Bytes) {
        (320, 180, Bytes::from_static(data))
    }

    #[test]
    fn hits_refresh_recency_and_large_frames_can_evict_multiple_entries() {
        let mut cache = Cache::new(6);
        cache.insert(key(1), frame(b"ab"));
        cache.insert(key(2), frame(b"cd"));
        cache.insert(key(3), frame(b"ef"));
        assert_eq!(cache.get(&key(1)), Some(frame(b"ab")));
        cache.insert(key(4), frame(b"ghij"));
        assert_eq!(cache.bytes(), 6);
        assert!(cache.get(&key(2)).is_none());
        assert!(cache.get(&key(3)).is_none());
        assert_eq!(cache.get(&key(1)), Some(frame(b"ab")));
        assert_eq!(cache.get(&key(4)), Some(frame(b"ghij")));
    }

    #[test]
    fn replacement_reclaims_bytes_and_refreshes_recency() {
        let mut cache = Cache::new(5);
        cache.insert(key(1), frame(b"abc"));
        cache.insert(key(2), frame(b"de"));
        cache.insert(key(1), frame(b"f"));
        assert_eq!(cache.bytes(), 3);
        cache.insert(key(3), frame(b"ghij"));
        assert!(cache.get(&key(2)).is_none());
        assert_eq!(cache.get(&key(1)), Some(frame(b"f")));
        assert_eq!(cache.bytes(), 5);
    }

    #[test]
    fn oversized_frames_do_not_flush_the_cache() {
        let mut cache = Cache::new(2);
        cache.insert(key(1), frame(b"ab"));
        cache.insert(key(2), frame(b"cde"));
        assert_eq!(cache.bytes(), 2);
        assert_eq!(cache.get(&key(1)), Some(frame(b"ab")));
        assert!(cache.get(&key(2)).is_none());

        let mut disabled = Cache::new(0);
        disabled.insert(key(1), frame(b""));
        assert!(disabled.get(&key(1)).is_none());
    }

    #[test]
    fn entry_limit_also_evicts_in_lru_order() {
        let mut cache = Cache::new(usize::MAX);
        for revision in 0..MAX_ENTRIES as u64 {
            cache.insert(key(revision), frame(b"x"));
        }
        assert!(cache.get(&key(0)).is_some());
        cache.insert(key(u64::MAX), frame(b"x"));
        assert_eq!(cache.bytes(), MAX_ENTRIES);
        assert!(cache.get(&key(1)).is_none());
        assert!(cache.get(&key(0)).is_some());
    }

    #[test]
    fn preemption_is_local_to_one_slot_and_connection() {
        let slots = Slots::default();
        let other = Slots::default();
        assert!(slots.accept(0, 7));
        assert!(slots.accept(1, 7));
        assert!(other.accept(0, 7));
        assert!(slots.accept(0, 9));
        assert!(!slots.current(0, 7));
        assert!(!slots.accept(0, 8));
        assert!(!slots.accept(0, 9));
        assert!(slots.current(0, 9));
        assert!(slots.current(1, 7));
        assert!(other.current(0, 7));
    }

    #[test]
    fn invalid_slots_and_unused_generations_are_never_current() {
        let slots = Slots::default();
        assert!(!slots.current(0, 0));
        assert!(!slots.accept(0, 0));
        assert!(!slots.accept(2, 1));
        assert!(!slots.current(2, 1));
        assert!(slots.accept(1, u64::MAX));
        assert!(!slots.accept(1, 1));
        assert!(slots.current(1, u64::MAX));
    }
}
