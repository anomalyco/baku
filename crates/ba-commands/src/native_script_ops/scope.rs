//! The run in progress on this thread. The program's host functions are `'static` closures the
//! VM calls back on the thread that runs it, so they reach the engine, the command hook and the
//! run's state through this one slot rather than through anything they capture.

use super::fs::Jail;
use super::origin::Policy;
use super::{CancelCheck, CommandHost};
use ba_core::dom::{Handle, Kind, NativeEngine, RnaRef, ShimError};
use ba_protocol::CommandError;
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

/// The program's references to the document: one number per data-block, record, collection or
/// root, for the whole run, so one data-block is one JavaScript object.
#[derive(Default)]
pub(super) struct Refs {
    list: Vec<RnaRef>,
    records: HashMap<Handle, u32>,
    ids: HashMap<Kind, u32>,
    children: HashMap<(Handle, String), u32>,
    fixed: [Option<u32>; 3],
}

impl Refs {
    pub(super) fn intern(&mut self, reference: RnaRef) -> f64 {
        let next = self.list.len() as u32;
        let slot = match &reference {
            RnaRef::Record(handle) => *self.records.entry(*handle).or_insert(next),
            RnaRef::Ids(kind) => *self.ids.entry(*kind).or_insert(next),
            RnaRef::Children(handle, key) => {
                *self.children.entry((*handle, key.clone())).or_insert(next)
            }
            RnaRef::Data => *self.fixed[0].get_or_insert(next),
            RnaRef::Context => *self.fixed[1].get_or_insert(next),
            RnaRef::Selected => *self.fixed[2].get_or_insert(next),
        };
        if slot == next {
            self.list.push(reference);
        }
        f64::from(slot)
    }

    pub(super) fn get(&self, id: f64) -> Result<RnaRef, ShimError> {
        if !id.is_finite() || id.fract() != 0. || id < 0. {
            return Err(ShimError::invalid("invalid data handle"));
        }
        self.list
            .get(id as usize)
            .cloned()
            .ok_or_else(|| ShimError::removed("unknown data handle"))
    }

    pub(super) fn record(&self, id: f64) -> Result<Handle, ShimError> {
        match self.get(id)? {
            RnaRef::Record(handle) => Ok(handle),
            _ => Err(ShimError::invalid("expected a data-block or record")),
        }
    }
}

/// What the run's calls cost and how the first failing one failed.
#[derive(Default)]
pub(super) struct Stats {
    pub(super) count: u64,
    pub(super) ms: f64,
    pub(super) commands: BTreeMap<String, (u64, u64, f64)>,
    pub(super) first_error: Option<Value>,
    pub(super) last_error: Option<(String, CommandError)>,
}

impl Stats {
    pub(super) fn record<T>(
        &mut self,
        cmd: &str,
        result: &Result<T, CommandError>,
        location: Option<(u32, u32)>,
        started: Instant,
    ) {
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        self.count += 1;
        self.ms += ms;
        let entry = self.commands.entry(cmd.to_string()).or_default();
        entry.0 += 1;
        entry.2 += ms;
        if let Err(error) = result {
            entry.1 += 1;
            if self.first_error.is_none() {
                let mut first =
                    json!({"command": cmd, "code": error.code.as_str(), "message": error.message});
                if let Some(hint) = &error.fix_hint {
                    first["fix_hint"] = json!(hint);
                }
                if let Some(details) = &error.details {
                    first["details"] = details.clone();
                }
                if let Some((line, column)) = location {
                    first["line"] = json!(line);
                    first["column"] = json!(column);
                }
                self.first_error = Some(first);
            }
            self.last_error = Some((format!("{cmd}: {}", error.message), error.clone()));
        }
    }
}

/// Everything a host function of the running program may reach.
pub(super) struct Run<'a> {
    pub(super) engine: &'a mut NativeEngine,
    pub(super) commands: &'a mut dyn CommandHost,
    pub(super) cancel: Option<CancelCheck>,
    pub(super) budget: Arc<super::budget::Budget>,
    pub(super) policy: Policy,
    pub(super) jail: Arc<Jail>,
    pub(super) refs: Refs,
    pub(super) stats: Stats,
    pub(super) warnings: Vec<String>,
    pub(super) files: Vec<String>,
    pub(super) previews: Vec<String>,
    /// The run wrote the document, or called something that may have: a failed run puts the
    /// document back.
    pub(super) touched: bool,
    /// A command that writes the scene ran: the result reports what changed, were it nothing.
    pub(super) wrote: bool,
    /// The .blend files session.save wrote during the run: a rollback does not unsave them.
    pub(super) saved: Vec<String>,
    /// The document as it was before each operator with a script body now running, innermost
    /// last: one that fails is put back to it.
    pub(super) operators: Vec<ba_core::dom::Checkpoint>,
    /// The command that last replaced the open document during the run, if one did.
    pub(super) replaced: Option<serde_json::Value>,
    pub(super) max_array_length: u64,
    pub(super) max_heap_bytes: u64,
    /// The assets of each extension operation the run resolved, by its selector: an asset is
    /// read as it was pinned then.
    pub(super) asset_pins: HashMap<String, BTreeMap<String, ba_ext::AssetSpec>>,
    /// The properties (and elements, -1 for all of one) the program wrote since the frame last
    /// changed: each reads back as written, not as animated.
    pub(super) held: HashSet<(Handle, String, i32)>,
    /// What the engine noted as a write over an F-curve when it was the host that settled a
    /// property on its animated value: not a write to warn the program about.
    pub(super) flushed: HashMap<(Handle, String), Vec<Value>>,
    /// The document at the last clean baseline (run start or non-copy save/open/reset).
    pub(super) clean: ba_core::dom::Checkpoint,
    /// Per-object mode set via `bpy.ops.object.mode_set` during this run (default `"OBJECT"`).
    pub(super) modes: HashMap<u64, String>,
    /// Written scalar values since the last frame_set/update, and values overwritten by evaluation.
    pub(super) held_values: HashMap<(Handle, String, i32), f64>,
    pub(super) clobbered: HashMap<(Handle, String, i32), f64>,
    pub(super) clobber_events: Vec<(String, String, i32, f64, f64, f64)>,
}

impl Run<'_> {
    /// Whether the run was cancelled or used its budget: every host call ends it then.
    pub(super) fn cancelled(&self) -> bool {
        self.budget.spent() || self.cancel.as_ref().is_some_and(|check| check())
    }

    pub(super) fn is_dirty(&self) -> bool {
        self.commands
            .is_dirty(self.engine)
            .unwrap_or_else(|| self.engine.diff(&self.clean).authored_changed)
    }

    pub(super) fn object_mode(&self, handle: Handle) -> &str {
        if let Some(mode) = self.modes.get(&handle.old()) {
            return mode.as_str();
        }
        match self.engine.value(handle).map(|v| v.int("mode")).unwrap_or(0) {
            1 => "EDIT",
            2 => "SCULPT",
            4 => "VERTEX_PAINT",
            8 => "WEIGHT_PAINT",
            16 => "TEXTURE_PAINT",
            32 => "PARTICLE_EDIT",
            64 => "POSE",
            _ => "OBJECT",
        }
    }
}

thread_local! {
    static ACTIVE: Cell<*mut Run<'static>> = const { Cell::new(std::ptr::null_mut()) };
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

thread_local! {
    static JAIL: std::cell::RefCell<Option<Arc<Jail>>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn with_jail<T>(jail: Arc<Jail>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<Jail>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            JAIL.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(JAIL.with(|slot| slot.borrow_mut().replace(jail)));
    f()
}

/// The file roots of the program running on this thread: a command the program calls reads and
/// writes its files under them, as the program's own `fs` does. None outside a run.
pub fn active_jail() -> Option<Arc<Jail>> {
    JAIL.with(|slot| slot.borrow().clone())
}

/// Whether a program is running on this thread. A command that would start another VM here
/// must refuse: it would replace the running program's state.
pub fn in_script() -> bool {
    DEPTH.with(Cell::get) > 0
}

/// Run `f` with `run` as this thread's run: its host functions find it through [`with_run`].
pub(super) fn enter<R>(run: &mut Run<'_>, f: impl FnOnce() -> R) -> R {
    struct Leave(*mut Run<'static>);
    impl Drop for Leave {
        fn drop(&mut self) {
            ACTIVE.with(|active| active.set(self.0));
            DEPTH.with(|depth| depth.set(depth.get() - 1));
        }
    }
    let pointer = std::ptr::from_mut(run).cast::<Run<'static>>();
    let _leave = Leave(ACTIVE.with(|active| active.replace(pointer)));
    DEPTH.with(|depth| depth.set(depth.get() + 1));
    f()
}

/// `f` with the run on this thread, or None when there is none or a host function is already
/// using it (a call made from inside another host call).
pub(super) fn with_run<R>(f: impl FnOnce(&mut Run<'_>) -> R) -> Option<R> {
    struct Restore(*mut Run<'static>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.with(|active| active.set(self.0));
        }
    }
    // Taken, not copied: while `f` holds the reference no other call can make a second one.
    let pointer = ACTIVE.with(|active| active.replace(std::ptr::null_mut()));
    if pointer.is_null() {
        return None;
    }
    let _restore = Restore(pointer);
    // SAFETY: `enter` stored this pointer from an exclusive borrow that it holds until it
    // returns, and clears it on the way out (an unwind included), so the run outlives every
    // use here. The slot is thread-local and was emptied above, so this is the only reference
    // made from it until `_restore` puts it back.
    let run = unsafe { &mut *pointer };
    Some(f(run))
}
