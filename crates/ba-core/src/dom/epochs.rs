//! A store refuses to resurrect tombstoned entities. An explicit undo or a
//! return to a previously evaluated frame can legitimately do exactly that.
//! Rotate the editor on that boundary and hand existing readers a delta from
//! the last immutable head. Never publish a transaction's private revisions.
use super::{Document, NativeEngine, Result, ShimError};
use crate::{SceneStore, scene};
use ba_data_abi::scene_graph::{Id, RevisionDelta, Snapshot};
use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

#[derive(Default)]
pub(super) struct Epochs {
    retired: Mutex<HashSet<Id>>,
    pub(super) readers: Vec<std::sync::Weak<Queue>>,
}

type Queue = Mutex<std::collections::VecDeque<crate::Subscription>>;

/// Revision-ordered BSG1 deltas, including restores and document replacements.
pub struct Subscription {
    queue: Arc<Queue>,
    cursor: u64,
}
impl Subscription {
    pub fn cursor(&self) -> u64 {
        self.cursor
    }
    pub fn try_recv(&mut self) -> Option<Arc<RevisionDelta>> {
        let mut q = self.queue.lock().unwrap();
        loop {
            if let Some(delta) = q.front_mut()?.try_recv() {
                self.cursor = delta.revision;
                return Some(delta);
            }
            if q.len() == 1 {
                return None;
            }
            q.pop_front();
        }
    }
}

impl Epochs {
    fn retired_is_empty(&self) -> bool {
        self.retired
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }
    fn retired_contains(&self, id: &Id) -> bool {
        self.retired
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(id)
    }
    fn retire(&self, ids: impl IntoIterator<Item = Id>) {
        self.retired
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(ids);
    }
    fn clear_retired(&self) {
        self.retired
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

impl NativeEngine {
    pub fn subscribe(&mut self, name: &str) -> Subscription {
        if self.doc.dirty
            && let Ok(flushed) = self.doc.flush_document()
        {
            let graph = Arc::clone(&flushed.graph);
            if graph.root() != self.store.head().root() {
                if let Err(error) = self.publish((*flushed).clone(), (*graph).clone()) {
                    debug_assert!(false, "deferred subscribe publish failed: {error}");
                }
            } else {
                self.doc = (*flushed).clone();
                self.doc.graph = self.store.head();
            }
        }
        let reader = self.store.subscribe(name);
        let cursor = reader.cursor();
        let queue = Arc::new(Mutex::new(std::collections::VecDeque::from([reader])));
        self.epochs.readers.retain(|r| r.strong_count() > 0);
        self.epochs.readers.push(Arc::downgrade(&queue));
        Subscription { queue, cursor }
    }

    /// Publish an evaluated graph observed through `&`-methods such as
    /// `snapshot`. A tombstone resurrection needs a new editor and readers, so
    /// it returns `false` and leaves publication to the next mutable flush.
    pub(super) fn publish_deferred(&self, graph: &Snapshot) -> Result<bool> {
        let before = self.store.head();
        if graph.root() == before.root() {
            return Ok(true);
        }
        let base = before.revision();
        let mut graph = graph.clone();
        if graph.revision() > base.saturating_add(1) {
            graph = scene::rebuild(&graph)?.build().map_err(ShimError::value)?;
        }
        if !self.epochs.retired_is_empty()
            && scene::entities(&graph).any(|e| self.epochs.retired_contains(&e.id))
        {
            return Ok(false);
        }
        let removed: Vec<_> = scene::entities(&before)
            .filter(|e| graph.entity(e.id).is_none())
            .map(|e| e.id)
            .collect();
        self.store.publish(base, "dom", graph)?;
        self.epochs.retire(removed);
        Ok(true)
    }

    pub(super) fn publish(&mut self, doc: Document, mut graph: Snapshot) -> Result<()> {
        let before = self.store.head();
        let base = before.revision();
        if graph.revision() > base.saturating_add(1) {
            graph = scene::rebuild(&graph)?.build().map_err(ShimError::value)?;
        }
        let rotate = !self.epochs.retired_is_empty()
            && scene::entities(&graph).any(|e| self.epochs.retired_contains(&e.id));
        let removed: Vec<_> = scene::entities(&before)
            .filter(|e| graph.entity(e.id).is_none())
            .map(|e| e.id)
            .collect();
        if rotate {
            let store = SceneStore::new((*before).clone());
            let readers: Vec<_> = self
                .epochs
                .readers
                .iter()
                .filter_map(|w| w.upgrade())
                .map(|q| (q, store.subscribe("dom")))
                .collect();
            store.publish(base, "dom.restore", graph)?;
            for (queue, reader) in readers {
                queue.lock().unwrap().push_back(reader);
            }
            if let Some(live) = &self.renderer {
                live.reattach(&store);
            }
            self.store = store;
            self.epochs.clear_retired();
        } else {
            self.store.publish(base, "dom", graph)?;
        }
        self.epochs.retire(removed);
        let mut doc = doc;
        doc.graph = self.store.head();
        self.doc = doc;
        Ok(())
    }
}
