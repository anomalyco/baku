//! SDNA library append/link/override and library ID inspection.

use super::core::decode_err;
use super::{Blend, Error, Result};
use crate::hook::{self, WriteOutFn};
use crate::wire::{R, W};
use std::path::Path;

const OP_INSPECT: u32 = 0x0293;
const OP_CATALOGS: u32 = 0x0294;
const OP_MERGE: u32 = 0x0295;
const OP_MERGE_WITH: u32 = 0x0296;
const OP_RELOAD: u32 = 0x0297;
const OP_RELOAD_WITH: u32 = 0x0298;

/// How [`merge`] attaches copied data-blocks to the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Append editable local copies (no `id.lib`).
    Append,
    /// Link copies to a real `Library` (`LI`) datablock at the given path.
    Link,
    /// Link the originals and create local, editable overrides with `IDOverrideLibrary`.
    Override,
}

/// The merged blend bytes and the target addresses of the requested roots, in
/// the same order as the `roots` argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Merge {
    pub bytes: Vec<u8>,
    pub roots: Vec<u64>,
}

/// One listed ID datablock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Block address in the inspected file.
    pub old: u64,
    /// ID name without its two-letter code prefix.
    pub name: String,
    /// Two-letter ID code (e.g. `OB`, `ME`, `MA`).
    pub code: String,
    /// The bpy.data collection name corresponding to `code` when known.
    pub plural: String,
    /// Raw `id.lib` Library address, zero for local IDs.
    pub library: u64,
    /// Alias of [`Entry::library`].
    pub lib: u64,
    /// Whether the ID has a non-null `id.lib` pointer.
    pub linked: bool,
    /// Whether the ID carries a non-null `asset_data` pointer.
    pub asset: bool,
    /// Alias of [`Entry::asset`].
    pub is_asset: bool,
    pub description: String,
    pub author: String,
    pub license: String,
    pub copyright: String,
    /// Asset catalog UUID formatted as Blender prints it.
    pub catalog_id: String,
    /// Asset catalog simple name stored in the blend.
    pub catalog: String,
    /// Alias of [`Entry::catalog`].
    pub catalog_simple_name: String,
    pub tags: Vec<String>,
}

/// One entry in blender_assets.cats.txt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catalog {
    pub id: String,
    pub path: String,
    pub simple_name: String,
}

fn mode_tag(mode: Mode) -> u8 {
    match mode {
        Mode::Append => 0,
        Mode::Link => 1,
        Mode::Override => 2,
    }
}

fn read_entry(r: &mut R<'_>) -> std::result::Result<Entry, String> {
    Ok(Entry {
        old: r.u64()?,
        name: r.str()?,
        code: r.str()?,
        plural: r.str()?,
        library: r.u64()?,
        lib: r.u64()?,
        linked: r.bool()?,
        asset: r.bool()?,
        is_asset: r.bool()?,
        description: r.str()?,
        author: r.str()?,
        license: r.str()?,
        copyright: r.str()?,
        catalog_id: r.str()?,
        catalog: r.str()?,
        catalog_simple_name: r.str()?,
        tags: r.strs()?,
    })
}

fn read_catalog(r: &mut R<'_>) -> std::result::Result<Catalog, String> {
    Ok(Catalog {
        id: r.str()?,
        path: r.str()?,
        simple_name: r.str()?,
    })
}

fn read_merge(r: &mut R<'_>) -> std::result::Result<Merge, String> {
    Ok(Merge {
        bytes: r.bytes()?,
        roots: r.u64s()?,
    })
}

fn read_optional_bytes(r: &mut R<'_>) -> std::result::Result<Option<Vec<u8>>, String> {
    if r.bool()? {
        Ok(Some(r.bytes()?))
    } else {
        Ok(None)
    }
}

/// List ID datablocks in `file`. With `assets_only`, only IDs carrying real
/// `AssetMetaData` are returned.
pub fn inspect(file: &Blend<'_>, assets_only: bool) -> Vec<Entry> {
    let mut w = W::new();
    w.u64(file.handle());
    w.bool(assets_only);
    let (rc, out) = file.call(OP_INSPECT, &w.buf);
    if rc != 0 {
        return Vec::new();
    }
    let mut r = R::new(&out);
    let n = match r.usize() {
        Ok(n) => n,
        Err(_) => return Vec::new(),
    };
    let mut entries = Vec::with_capacity(n);
    for _ in 0..n {
        match read_entry(&mut r) {
            Ok(v) => entries.push(v),
            Err(_) => break,
        }
    }
    entries
}

/// Read `blender_assets.cats.txt` from a library directory.
pub fn catalogs(library: &Path) -> Result<Vec<Catalog>> {
    let mut w = W::new();
    w.try_path(library).map_err(Error::Invalid)?;
    let (rc, out) = hook::call(OP_CATALOGS, &w.buf, &[], &[]);
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    let mut r = R::new(&out);
    let n = r.usize().map_err(Error::Invalid)?;
    let mut items = Vec::with_capacity(n);
    for _ in 0..n {
        items.push(read_catalog(&mut r).map_err(Error::Invalid)?);
    }
    Ok(items)
}

/// Merge data-blocks from `source` into `target`.
pub fn merge(
    target: &Blend<'_>,
    source: &Blend<'_>,
    path: &str,
    roots: &[u64],
    mode: Mode,
) -> Result<Merge> {
    let mut w = W::new();
    w.u64(target.handle());
    w.u64(source.handle());
    w.str(path);
    w.u64s(roots);
    w.u8(mode_tag(mode));
    let (rc, out) = hook::call(OP_MERGE, &w.buf, target.aux(), source.aux());
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    let mut r = R::new(&out);
    read_merge(&mut r).map_err(Error::Invalid)
}

fn error_payload(err: &Error) -> Vec<u8> {
    let mut out = Vec::new();
    match err {
        Error::Invalid(msg) => {
            out.push(0);
            out.extend_from_slice(msg.as_bytes());
        }
        Error::Io(e) => {
            out.push(1);
            out.extend_from_slice(e.to_string().as_bytes());
        }
    }
    out
}

fn callback_emit(out_fn: WriteOutFn, out_ctx: u64, bytes: &[u8]) {
    if !bytes.is_empty() {
        // SAFETY: out_fn is the live sink supplied by `ba_dos_invoke_rust_cb`.
        unsafe { out_fn(out_ctx, bytes.as_ptr(), bytes.len()) };
    }
}

struct MergeCtx<'a, F> {
    read: &'a mut F,
}

unsafe extern "C" fn linker_merge_cb<F: FnMut(&str) -> Result<Vec<u8>>>(
    cb_ctx: u64,
    _kind: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_fn: WriteOutFn,
    out_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let input: &[u8] = if in_len == 0 {
            &[]
        } else {
            // SAFETY: the pure-Blood callback provides a valid slice for this call.
            unsafe { std::slice::from_raw_parts(in_ptr, in_len) }
        };
        let mut r = R::new(input);
        let path = match r.str() {
            Ok(p) => p,
            Err(_) => {
                let payload = error_payload(&Error::Invalid(
                    "invalid merge read callback payload".to_owned(),
                ));
                callback_emit(out_fn, out_ctx, &payload);
                return 1;
            }
        };
        // SAFETY: cb_ctx is the pointer to the stack `MergeCtx` for this synchronous call.
        let state = unsafe { &mut *(cb_ctx as usize as *mut MergeCtx<'_, F>) };
        match (state.read)(&path) {
            Ok(bytes) => {
                callback_emit(out_fn, out_ctx, &bytes);
                0
            }
            Err(err) => {
                let payload = error_payload(&err);
                callback_emit(out_fn, out_ctx, &payload);
                1
            }
        }
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            let payload = error_payload(&Error::Invalid("merge read callback panicked".to_owned()));
            callback_emit(out_fn, out_ctx, &payload);
            1
        }
    }
}

/// Load nested LI/ID references through the caller's file policy.
pub fn merge_with<F: FnMut(&str) -> Result<Vec<u8>>>(
    target: &Blend<'_>,
    source: &Blend<'_>,
    source_path: &str,
    stored_path: &str,
    roots: &[u64],
    mode: Mode,
    mut read: F,
) -> Result<Merge> {
    let mut ctx = MergeCtx { read: &mut read };
    let cb_fp = linker_merge_cb::<F> as *const () as usize as u64;
    let cb_ctx = (&mut ctx as *mut MergeCtx<'_, F>) as usize as u64;
    let mut w = W::new();
    w.u64(target.handle());
    w.u64(source.handle());
    w.str(source_path);
    w.str(stored_path);
    w.u64s(roots);
    w.u8(mode_tag(mode));
    w.u64(cb_fp);
    w.u64(cb_ctx);
    let (rc, out) = hook::call(OP_MERGE_WITH, &w.buf, target.aux(), source.aux());
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    let mut r = R::new(&out);
    read_merge(&mut r).map_err(Error::Invalid)
}

/// Reload all reachable linked `Library` (`LI`) datablocks from disk.
pub fn reload_libraries(target: &Blend<'_>, doc_path: &Path) -> Result<Option<Vec<u8>>> {
    let mut w = W::new();
    w.u64(target.handle());
    w.try_path(doc_path).map_err(Error::Invalid)?;
    let (rc, out) = target.call(OP_RELOAD, &w.buf);
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    let mut r = R::new(&out);
    read_optional_bytes(&mut r).map_err(Error::Invalid)
}

struct ReloadCtx<'a, F> {
    read: &'a mut F,
}

unsafe extern "C" fn linker_reload_cb<F: FnMut(&str) -> Result<Option<Vec<u8>>>>(
    cb_ctx: u64,
    _kind: u32,
    in_ptr: *const u8,
    in_len: usize,
    out_fn: WriteOutFn,
    out_ctx: u64,
) -> i32 {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let input: &[u8] = if in_len == 0 {
            &[]
        } else {
            // SAFETY: the pure-Blood callback provides a valid slice for this call.
            unsafe { std::slice::from_raw_parts(in_ptr, in_len) }
        };
        let mut r = R::new(input);
        let path = match r.str() {
            Ok(p) => p,
            Err(_) => {
                let payload = error_payload(&Error::Invalid(
                    "invalid reload callback payload".to_owned(),
                ));
                callback_emit(out_fn, out_ctx, &payload);
                return 1;
            }
        };
        // SAFETY: cb_ctx is the pointer to the stack `ReloadCtx` for this synchronous call.
        let state = unsafe { &mut *(cb_ctx as usize as *mut ReloadCtx<'_, F>) };
        match (state.read)(&path) {
            Ok(Some(data)) => {
                let mut payload = Vec::with_capacity(1 + data.len());
                payload.push(1);
                payload.extend_from_slice(&data);
                callback_emit(out_fn, out_ctx, &payload);
                0
            }
            Ok(None) => {
                let payload = [0u8];
                callback_emit(out_fn, out_ctx, &payload);
                0
            }
            Err(err) => {
                let payload = error_payload(&err);
                callback_emit(out_fn, out_ctx, &payload);
                1
            }
        }
    }));
    match result {
        Ok(code) => code,
        Err(_) => {
            let payload = error_payload(&Error::Invalid("reload callback panicked".to_owned()));
            callback_emit(out_fn, out_ctx, &payload);
            1
        }
    }
}

/// Reload reachable linked libraries using a caller-supplied file loader `read`.
pub fn reload_libraries_with<F: FnMut(&str) -> Result<Option<Vec<u8>>>>(
    target: &Blend<'_>,
    doc_path: Option<&Path>,
    mut read: F,
) -> Result<Option<Vec<u8>>> {
    let mut ctx = ReloadCtx { read: &mut read };
    let cb_fp = linker_reload_cb::<F> as *const () as usize as u64;
    let cb_ctx = (&mut ctx as *mut ReloadCtx<'_, F>) as usize as u64;
    let doc = match doc_path {
        Some(p) => Some(
            p.to_str()
                .ok_or_else(|| Error::Invalid(format!("path is not valid UTF-8: {}", p.display())))?
                .to_owned(),
        ),
        None => None,
    };
    let mut w = W::new();
    w.u64(target.handle());
    w.opt_str(doc.as_deref());
    w.u64(cb_fp);
    w.u64(cb_ctx);
    let (rc, out) = target.call(OP_RELOAD_WITH, &w.buf);
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    let mut r = R::new(&out);
    read_optional_bytes(&mut r).map_err(Error::Invalid)
}
