//! The renderer's only writer. Keepalives are independent of Blender
//! callbacks: neither one expensive sample nor an unchanged queue position
//! has to produce progress to keep the connection alive.
use super::{Message, Stream};
use crate::wire_min::write_frame;
use std::{
    net::Shutdown,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::Duration,
};

enum Event {
    Working,
    Close,
    Reply(Message),
}
#[derive(Clone)]
pub(super) struct Output(mpsc::SyncSender<Event>);
pub(super) struct Writer {
    tx: Output,
    thread: Option<thread::JoinHandle<()>>,
}

impl Drop for Writer {
    fn drop(&mut self) {
        // Drain the reply queue, in particular a typed startup failure,
        // before the worker exits.
        if self.tx.0.send(Event::Close).is_err() {
            crate::actor_support::log("renderer writer closed")
        }
        if self.thread.take().is_some_and(|t| t.join().is_err()) {
            crate::actor_support::log("renderer writer panicked")
        }
    }
}

impl Output {
    pub(super) fn start(
        socket: &Stream,
        cancelled: Arc<AtomicBool>,
        interval: Duration,
    ) -> Result<(Self, Writer), String> {
        let mut stream = socket.try_clone().map_err(|e| e.to_string())?;
        let (tx, rx) = mpsc::sync_channel(16);
        let thread = thread::Builder::new()
            .name("renderer-writer".into())
            .spawn(move || {
                let mut active = true; // Initial reservation, including permit wait.
                loop {
                    let event = if active {
                        match rx.recv_timeout(interval) {
                            Ok(e) => e,
                            Err(RecvTimeoutError::Timeout) => Event::Reply(Message::Heartbeat),
                            Err(RecvTimeoutError::Disconnected) => break,
                        }
                    } else {
                        let Ok(e) = rx.recv() else { break };
                        e
                    };
                    let msg = match event {
                        Event::Close => break,
                        Event::Working => {
                            active = true;
                            continue;
                        }
                        Event::Reply(msg) => msg,
                    };
                    if !matches!(
                        msg,
                        Message::Progress(..)
                            | Message::FramePlan(_)
                            | Message::Status(_)
                            | Message::Heartbeat
                    ) {
                        active = false
                    }
                    if let Err(e) = write_frame(&mut stream, &msg) {
                        cancelled.store(true, Ordering::SeqCst);
                        crate::actor_support::log(&format!("renderer output: {e}"));
                        super::shutdown(&stream, Shutdown::Both);
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let output = Self(tx);
        Ok((
            output.clone(),
            Writer {
                tx: output,
                thread: Some(thread),
            },
        ))
    }
    pub(super) fn working(&self) -> Result<(), String> {
        self.0.send(Event::Working).map_err(|e| e.to_string())
    }
    pub(super) fn send(&self, msg: Message) -> Result<(), String> {
        self.0.send(Event::Reply(msg)).map_err(|e| e.to_string())
    }
}
