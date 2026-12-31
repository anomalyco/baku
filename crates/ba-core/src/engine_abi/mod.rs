//! Shared engine ABI data types and control-plane hook.

pub mod config;
pub mod cp_hook;
pub mod error;
pub mod ext_meta;
pub mod gpu_hook;
pub mod platform;
pub mod progress;

pub use config::{BaConfig, ConfigError, GpuMode, CYCLES_AUTO_ORDER, CYCLES_DEVICES};
pub use error::{
    CommandError, ErrorBody, ErrorCode, EXIT_CHECK_FAILED, EXIT_FAILURE, EXIT_NOT_FOUND, EXIT_STATE,
    EXIT_USAGE,
};
pub use platform::scratch_dir;
pub use progress::{
    KEEPALIVE_INTERVAL, PROTOCOL_VERSION, ProgressEvent, SILENCE_LIMIT, silence_limit, watch,
};
