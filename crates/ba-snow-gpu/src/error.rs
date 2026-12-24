use thiserror::Error;

/// Every way a snow bake can fail.
#[derive(Debug, Error)]
pub enum SnowError {
    #[error("invalid snow configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid snow geometry: {0}")]
    InvalidGeometry(String),
    #[error("snow GPU buffer '{kind}' needs {needed} entries, has {capacity}")]
    Overflow {
        kind: &'static str,
        needed: u64,
        capacity: u64,
    },
    #[error("corrupt .bsnow data: {0}")]
    Corrupt(String),
    #[error(transparent)]
    Gpu(#[from] ba_fluid_gpu::FluidError),
    #[error("snow I/O: {0}")]
    Io(#[from] std::io::Error),
}

pub type SnowResult<T> = Result<T, SnowError>;
