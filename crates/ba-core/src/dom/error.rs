//! Errors shared by the native DOM engine and its RNA/script bindings.
//!
//! The native engine keeps the
//! legacy status codes, the RNA error kinds scripts already branch on, and the
//! same protocol mapping protocol clients already expect.

use crate::engine_abi::{CommandError, ErrorCode};

pub const BA_OK: i32 = 0;
pub const BA_ERR_NOT_INIT: i32 = 1;
pub const BA_ERR_INVALID_ARG: i32 = 2;
pub const BA_ERR_NOT_FOUND: i32 = 3;
pub const BA_ERR_INVALID_STATE: i32 = 4;
pub const BA_ERR_BLENDER: i32 = 5;
pub const BA_ERR_DRIVER_UNSAFE: i32 = 6;
pub const BA_ERR_IO: i32 = 7;
pub const BA_ERR_INTERNAL: i32 = 8;
/// An operator/shim feature was refused (historically, operators that need Python).
pub const BA_ERR_OP_REFUSED: i32 = 9;

/// RNA failure kinds exposed as `Error.code` inside `script.run`.
pub const RNA_ERROR: &str = "RNA_ERROR";
pub const RNA_TYPE: &str = "RNA_TYPE";
pub const RNA_VALUE: &str = "RNA_VALUE";
pub const RNA_RANGE: &str = "RNA_RANGE";
pub const RNA_INDEX: &str = "RNA_INDEX";
pub const RNA_READ_ONLY: &str = "RNA_READ_ONLY";
pub const RNA_LINKED: &str = "RNA_LINKED";
pub const RNA_DRIVEN: &str = "RNA_DRIVEN";
pub const RNA_REMOVED: &str = "RNA_REMOVED";
pub const RNA_INVALID: &str = "RNA_INVALID";
pub const RNA_CALL: &str = "RNA_CALL";
pub const RNA_DENIED: &str = "RNA_DENIED";
pub const RNA_THREAD: &str = "RNA_THREAD";

/// Hint attached to a refused operator (`BA_ERR_OP_REFUSED`), matching the
/// legacy shim-to-protocol mapping.
pub const OP_REFUSED_HINT: &str = "Blender's own operators work, except the ones whose work is running Python, which this lib has no interpreter for: for those, use Baku's commands, the native bl_ops operators in script.run, D and C.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShimError {
    /// Legacy `BA_ERR_*` status code.
    pub code: i32,
    pub message: String,
    /// Legacy RNA error kind (`RNA_READ_ONLY`, `RNA_REMOVED`, ...).
    pub kind: &'static str,
}

pub type Result<T> = std::result::Result<T, ShimError>;

impl ShimError {
    pub const fn new(code: i32, kind: &'static str, message: String) -> Self {
        Self {
            code,
            message,
            kind,
        }
    }

    /// A non-finite value, bad shape, or otherwise invalid property value.
    pub fn value(message: impl ToString) -> Self {
        Self::new(BA_ERR_INVALID_ARG, RNA_VALUE, message.to_string())
    }

    /// A numeric value outside a property's hard range.
    pub fn range(message: impl ToString) -> Self {
        Self::new(BA_ERR_INVALID_ARG, RNA_RANGE, message.to_string())
    }

    /// A write to read-only or linked/preferences data.
    pub fn read_only(message: impl ToString) -> Self {
        Self::new(BA_ERR_INVALID_STATE, RNA_READ_ONLY, message.to_string())
    }

    /// A write to a linked socket or other linked data.
    pub fn linked(message: impl ToString) -> Self {
        Self::new(BA_ERR_INVALID_ARG, RNA_LINKED, message.to_string())
    }

    /// A write to a property currently controlled by a driver.
    pub fn driven(message: impl ToString) -> Self {
        Self::new(BA_ERR_INVALID_ARG, RNA_DRIVEN, message.to_string())
    }

    /// A stale/removed handle or datablock.
    pub fn removed(message: impl ToString) -> Self {
        Self::new(BA_ERR_INVALID_STATE, RNA_REMOVED, message.to_string())
    }

    /// A missing named object, datablock, property, or path. Scripts see the
    /// legacy RNA type error; the protocol sees NOT_FOUND.
    pub fn missing(message: impl ToString) -> Self {
        Self::new(BA_ERR_NOT_FOUND, RNA_TYPE, message.to_string())
    }

    /// An invalid handle, index, type, or argument.
    pub fn invalid(message: impl ToString) -> Self {
        Self::new(BA_ERR_INVALID_ARG, RNA_INVALID, message.to_string())
    }

    /// An operation the native DOM does not support.
    pub fn unsupported(message: impl ToString) -> Self {
        Self::new(BA_ERR_INVALID_ARG, RNA_ERROR, message.to_string())
    }

    /// Protocol code for this failure, preserving the legacy mapping in
    /// `ba-commands`' `map_shim_err`.
    pub fn protocol_code(&self) -> ErrorCode {
        match self.code {
            BA_ERR_NOT_FOUND => ErrorCode::NotFound,
            BA_ERR_INVALID_ARG => ErrorCode::ValidationError,
            BA_ERR_INVALID_STATE => ErrorCode::InvalidState,
            BA_ERR_DRIVER_UNSAFE => ErrorCode::DriverUnsafe,
            BA_ERR_OP_REFUSED => ErrorCode::ValidationError,
            _ => ErrorCode::BlenderError,
        }
    }

    /// Map into a protocol `CommandError`, including the legacy operator hint.
    pub fn command_error(self) -> CommandError {
        let code = self.protocol_code();
        let err = CommandError::new(code, self.message);
        if self.code == BA_ERR_OP_REFUSED {
            err.with_hint(OP_REFUSED_HINT)
        } else {
            err
        }
    }
}

impl std::fmt::Display for ShimError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[ba_status={}] {}", self.code, self.message)
    }
}

impl std::error::Error for ShimError {}

impl From<ShimError> for CommandError {
    fn from(error: ShimError) -> Self {
        error.command_error()
    }
}

impl From<ShimError> for ErrorCode {
    fn from(error: ShimError) -> Self {
        error.protocol_code()
    }
}

impl From<anyhow::Error> for ShimError {
    fn from(error: anyhow::Error) -> Self {
        Self::new(BA_ERR_INTERNAL, RNA_ERROR, format!("{error:#}"))
    }
}

impl From<ba_data_abi::blend::Error> for ShimError {
    fn from(error: ba_data_abi::blend::Error) -> Self {
        match error {
            ba_data_abi::blend::Error::Invalid(message) => Self::new(
                BA_ERR_BLENDER,
                RNA_ERROR,
                format!("invalid blend: {message}"),
            ),
            ba_data_abi::blend::Error::Io(error) => error.into(),
        }
    }
}

impl From<std::io::Error> for ShimError {
    fn from(error: std::io::Error) -> Self {
        Self::new(BA_ERR_IO, RNA_ERROR, error.to_string())
    }
}

impl From<serde_json::Error> for ShimError {
    fn from(error: serde_json::Error) -> Self {
        Self::invalid(error.to_string())
    }
}
