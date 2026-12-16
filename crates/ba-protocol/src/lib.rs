//! Wire protocol, error codes, config, framing, transport and platform paths for Baku.
//!
//! The crate intentionally has no Blender dependency: the fast CLI and the MCP
//! server can speak this protocol without loading libbaku.so.

pub mod config;
pub mod error;
#[cfg(feature = "farm")]
pub mod farm;
pub mod framing;
pub mod messages;
pub mod platform;
pub mod shm;
pub mod transport;

mod wire;

pub use config::{
    BaConfig, CYCLES_AUTO_ORDER, CYCLES_DEVICES, ConfigError, DEFAULT_SHADER_CACHE_SIZE,
    ENV_CONFIG_PATH, ENV_OVERRIDES, GpuDecision, GpuMode,
};
pub use error::{CommandError, ErrorBody, ErrorCode};
pub use framing::{
    LENGTH_PREFIX_BYTES, MAX_FRAME_BYTES, encode_frame, read_frame, read_frame_with_limit,
    write_frame, write_frame_with_limit,
};
pub use messages::{
    JobStatus, KEEPALIVE_INTERVAL, PROTOCOL_VERSION, ProgressEvent, Request, Response,
    SILENCE_LIMIT, keepalive, silence_limit,
};
pub use shm::{
    MeshBuffers, ShmError, mesh_shm_path, read_mesh_shm, remove_mesh_shm, scratch_dir,
    write_mesh_shm, write_mesh_shm_to,
};
pub mod watch;
