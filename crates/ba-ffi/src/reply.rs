//! Calls that change something and answer with more than the caller has room for.
//!
//! The caller learns the size from `BA_BUFFER_TOO_SMALL` and repeats the call. What it did
//! must not happen twice, so its reply is kept for that repetition.
use crate::{BaStatus, Result};
use std::{any::Any, cell::RefCell};

struct Kept {
    call: Vec<u8>,
    reply: Box<dyn Any>,
}

thread_local! {
    static KEPT: RefCell<Option<Kept>> = const { RefCell::new(None) };
}

/// What makes a call the same call: its name, scene and arguments.
pub(crate) fn call(name: &str, scene: u64, arguments: &[&[u8]]) -> Vec<u8> {
    let mut key = scene.to_le_bytes().to_vec();
    for part in [name.as_bytes()].iter().chain(arguments) {
        key.extend((part.len() as u64).to_le_bytes());
        key.extend(*part);
    }
    key
}

/// Hands `deliver` the reply of `run`, or the one kept from this same call if it was the
/// last to come through here on this thread and its reply did not fit.
pub(crate) fn once<T: 'static>(
    call: Vec<u8>,
    run: impl FnOnce() -> Result<T>,
    deliver: impl FnOnce(&T) -> Result,
) -> Result {
    let kept = (KEPT.take())
        .filter(|kept| kept.call == call)
        .and_then(|kept| kept.reply.downcast::<T>().ok());
    // `run` may come back here through an extension, so nothing is borrowed.
    let reply = match kept {
        Some(reply) => reply,
        None => Box::new(run()?),
    };
    let delivered = deliver(&reply);
    if matches!(delivered, Err((BaStatus::BufferTooSmall, _))) {
        KEPT.set(Some(Kept { call, reply }));
    }
    delivered
}