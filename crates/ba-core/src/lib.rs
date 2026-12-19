//! Opt-in local coordinator. Construction, session capabilities and the
//! compiler backend belong to the host, never to a remote request.
#![deny(unsafe_op_in_unsafe_fn)]
pub mod broker;
pub mod compiler;
pub mod ipc;
pub mod projection;
pub mod route;
pub mod session;

#[cfg_attr(unix, path = "unix.rs")]
#[cfg_attr(windows, path = "windows.rs")]
mod transport;

pub use broker::CoreBroker;
pub use ipc::Client;
pub use session::{CommitRequest, ConflictError, Edit, Session};
