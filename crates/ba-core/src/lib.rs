//! Local coordinator. Construction, session capabilities and the
//! compiler backend belong to the host, never to a remote request.
#![deny(unsafe_op_in_unsafe_fn)]
pub mod blend_bridge;
pub mod bmesh;
pub mod cam_sidecar;
pub mod broker;
pub mod compiler;
pub mod compositor;
pub mod cycles_live;
pub mod dom;
pub mod geonodes_bridge;
pub mod glb;
pub mod ipc;
pub mod lasso;
pub mod lightmap;
pub mod lint;
pub mod perf_ring;
pub mod preview_raster;
pub mod projection;
pub mod route;
pub mod scene;
pub mod schema_oracle;
pub mod session;
pub mod shader_limits;
mod store;
pub mod studio;
mod tandem;
mod triangulate;
pub mod viewport;

#[cfg_attr(unix, path = "unix.rs")]
#[cfg_attr(windows, path = "windows.rs")]
mod transport;

pub use ba_scene_graph::ActorRole;
pub use broker::CoreBroker;
pub use ipc::Client;
pub use session::{CommitRequest, ConflictError, Edit, Session};
pub use store::{SceneStore, Subscription};
pub use tandem::{AgentBatch, ExternalEdit};
