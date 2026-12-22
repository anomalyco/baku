//! A store refuses to resurrect tombstoned entities. An explicit undo or a
//! return to a previously evaluated frame can legitimately do exactly that.
//! Rotate the editor on that boundary and hand existing readers a delta from
//! the last immutable head. Never publish a transaction's private revisions.
use super::{Document, NativeEngine, Result, ShimError};
use crate::{SceneStore, scene};
use ba_scene_graph::{Id, RevisionDelta, Snapshot};
use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

#[derive(Default)]
pub(super) struct Epochs {
    retired: HashSet<Id>,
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

impl NativeEngine {
    pub fn subscribe(&mut self, name: &str) -> Subscription {
        let reader = self.store.subscribe(name);
        let cursor = reader.cursor();
        let queue = Arc::new(Mutex::new(std::collections::VecDeque::from([reader])));
        self.epochs.readers.retain(|r| r.strong_count() > 0);
        self.epochs.readers.push(Arc::downgrade(&queue));
        Subscription { queue, cursor }
    }
    pub(super) fn publish(&mut self, doc: Document, mut graph: Snapshot) -> Result<()> {
        let before = self.snapshot();
        let base = before.revision();
        if graph.revision() > base.saturating_add(1) {
            graph = scene::rebuild(&graph)?.build().map_err(ShimError::value)?;
        }
        let rotate = scene::entities(&graph).any(|e| self.epochs.retired.contains(&e.id));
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
            self.epochs.retired.clear();
        } else {
            self.store.publish(base, "dom", graph)?;
        }
        self.epochs.retired.extend(removed);
        self.doc = doc;
        Ok(())
    }
}
