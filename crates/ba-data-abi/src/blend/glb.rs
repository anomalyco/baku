//! Static, authored mesh scenes as glTF 2.0 binary. No Blender runtime.

use std::io::Write;
use std::path::Path;

use super::core::decode_err;
use super::{Blend, Error, Result};
use crate::wire::W;

const OP_GLB_EXPORT: u32 = 0x0240;

/// Encode the objects of a blend file. Pass the document's directory to
/// resolve relative textures, or `None` to use only embedded images.
pub fn export(blend: &Blend<'_>, base: Option<&Path>) -> Result<Vec<u8>> {
    let mut w = W::new();
    w.u64(blend.handle());
    match base {
        Some(p) => {
            w.bool(true);
            w.try_path(p).map_err(Error::Invalid)?;
        }
        None => w.bool(false),
    }
    let (rc, out) = blend.call(OP_GLB_EXPORT, &w.buf);
    if rc == 0 {
        Ok(out)
    } else {
        Err(decode_err(rc, &out))
    }
}

/// Like [`export`], without a second copy of the binary payload.
pub fn write(blend: &Blend<'_>, base: Option<&Path>, out: impl Write) -> Result<()> {
    let mut out = out;
    let bytes = export(blend, base)?;
    out.write_all(&bytes).map_err(Error::Io)?;
    Ok(())
}
