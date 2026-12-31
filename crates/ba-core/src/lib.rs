//! Engine core for Baku's native document model, rendering and geometry.
#![deny(unsafe_op_in_unsafe_fn)]
pub mod blend_bridge;
pub mod bmesh;
pub mod cam_sidecar;
pub mod compositor;
pub mod cycles_live;
pub mod dom;
pub mod engine_abi;
pub mod geonodes_bridge;
pub mod glb;
pub mod lasso;
pub mod lightmap;
pub mod lint;
pub mod perf_ring;
pub mod preview_raster;
pub mod scene;
pub mod schema_oracle;
pub mod session;
pub mod shader_limits;
mod store;
pub mod studio;
mod triangulate;
pub mod viewport;

pub use ba_data_abi::scene_graph::ActorRole;
pub use session::{AgentBatch, CommitRequest, ConflictError, Edit, ExternalEdit, Session};
pub use store::{SceneStore, Subscription};
