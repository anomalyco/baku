//! Encoded frames can be shared across sessions. Generations belong to a project and client.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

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
    // Loose takes can be overwritten without changing the project revision.
    source: Option<blake3::Hash>,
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
        self.get_verified(key, None)
    }
    pub(crate) fn get_verified(
        &mut self,
        key: &Key,
        source: Option<blake3::Hash>,
    ) -> Option<(u32, u32, Bytes)> {
        let entry = self.entries.get_mut(key)?;
        if entry.source != source {
            return None;
        }
        let key = self.recency.remove(&entry.stamp)?;
        self.clock += 1;
        entry.stamp = self.clock;
        self.recency.insert(entry.stamp, key);
        Some(entry.frame.clone())
    }

    pub fn insert(&mut self, key: Key, value: (u32, u32, Bytes)) {
        self.insert_verified(key, value, None)
    }
    pub(crate) fn insert_verified(
        &mut self,
        key: Key,
        value: (u32, u32, Bytes),
        source: Option<blake3::Hash>,
    ) {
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
                source,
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

const MAX_CLIENTS: usize = 64;

struct Client {
    project: String,
    id: u64,
    slots: Arc<Slots>,
}

/// One table per session, shared by pooled connections.
#[derive(Default)]
pub struct ClientSlots {
    // Least recently used first. Only idle entries may be evicted.
    clients: Mutex<VecDeque<Client>>,
}

impl ClientSlots {
    pub fn get(&self, project: &str, client_id: u64) -> Option<Arc<Slots>> {
        let mut clients = self.clients.lock().unwrap();
        let client = if let Some(index) = clients
            .iter()
            .position(|client| client.id == client_id && client.project == project)
        {
            clients.remove(index)?
        } else {
            if clients.len() == MAX_CLIENTS {
                let idle = clients
                    .iter()
                    .position(|client| Arc::strong_count(&client.slots) == 1)?;
                clients.remove(idle);
            }
            Client {
                project: project.into(),
                id: client_id,
                slots: Arc::default(),
            }
        };
        let slots = Arc::clone(&client.slots);
        clients.push_back(client);
        Some(slots)
    }
}

#[derive(Default)]
struct Slot {
    generation: u64,
    retryable: bool,
}

/// Project- and client-local high water marks. Zero denotes an unused slot.
#[derive(Default)]
pub struct Slots {
    latest: [Mutex<Slot>; 2],
}

impl Slots {
    /// Only a strictly newer request can preempt work in the same slot.
    pub fn accept(&self, slot: u8, generation: u64) -> bool {
        let Some(latest) = self.latest.get(usize::from(slot)) else {
            return false;
        };
        let mut latest = latest.lock().unwrap();
        if generation < latest.generation || (generation == latest.generation && !latest.retryable)
        {
            return false;
        }
        latest.generation = generation;
        latest.retryable = false;
        true
    }

    /// Allow one retry after Busy without lowering the high water mark.
    pub fn retry(&self, slot: u8, generation: u64) {
        if let Some(latest) = self.latest.get(usize::from(slot)) {
            let mut latest = latest.lock().unwrap();
            if generation != 0 && latest.generation == generation {
                latest.retryable = true;
            }
        }
    }

    pub fn current(&self, slot: u8, generation: u64) -> bool {
        generation != 0
            && self.latest.get(usize::from(slot)).is_some_and(|latest| {
                let latest = latest.lock().unwrap();
                latest.generation == generation && !latest.retryable
            })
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
    fn preemption_is_local_to_one_slot_and_client() {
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
    fn pooled_connections_share_generations_but_restarts_and_projects_do_not() {
        let clients = ClientSlots::default();
        let original = clients.get("a", 1).unwrap();
        assert!(original.accept(0, u64::MAX));
        assert!(!clients.get("a", 1).unwrap().accept(0, 1));
        assert!(clients.get("a", 2).unwrap().accept(0, 1));
        assert!(clients.get("b", 1).unwrap().accept(0, 1));
        assert!(original.current(0, u64::MAX));
    }

    #[test]
    fn full_table_preserves_active_clients_and_evicts_the_oldest_idle_client() {
        let clients = ClientSlots::default();
        let mut active: Vec<_> = (0..64).map(|id| clients.get("a", id).unwrap()).collect();
        assert!(clients.get("a", 64).is_none());
        assert!(Arc::ptr_eq(&active[63], &clients.get("a", 63).unwrap()));

        let second = Arc::downgrade(&active[1]);
        let third = Arc::downgrade(&active[2]);
        active.drain(1..=2);
        drop(clients.get("a", 1).unwrap());
        assert!(clients.get("a", 64).is_some());
        assert!(third.upgrade().is_none());
        assert!(second.upgrade().is_some());
        assert!(Arc::ptr_eq(&active[0], &clients.get("a", 0).unwrap()));
    }

    #[test]
    fn busy_allows_one_retry_without_reviving_older_work() {
        let slots = Slots::default();
        assert!(slots.accept(0, 7));
        assert!(slots.accept(0, 8));
        slots.retry(0, 8);
        assert!(!slots.current(0, 7));
        assert!(!slots.current(0, 8));
        assert!(!slots.accept(0, 7));
        assert!(slots.accept(0, 8));
        assert!(slots.current(0, 8));
        assert!(!slots.accept(0, 8));

        assert!(slots.accept(0, 9));
        slots.retry(0, 8);
        assert!(slots.current(0, 9));
        assert!(!slots.accept(0, 8));
        assert!(!slots.accept(0, 9));
    }

    #[test]
    fn invalid_slots_and_unused_generations_are_never_current() {
        let slots = Slots::default();
        slots.retry(0, 0);
        slots.retry(2, 1);
        assert!(!slots.current(0, 0));
        assert!(!slots.accept(0, 0));
        assert!(!slots.accept(2, 1));
        assert!(!slots.current(2, 1));
        assert!(slots.accept(1, u64::MAX));
        assert!(!slots.accept(1, 1));
        assert!(slots.current(1, u64::MAX));
    }
}
