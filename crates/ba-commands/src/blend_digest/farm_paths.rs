//! Path rewriting for a sealed farm copy of a .blend: part of `crate::blend_digest`, used by
//! the farm export. It is not in the module tree until that export is.
use super::*;

/// Fixed `char[N]` external asset path fields in `.blend` SDNA that may be
/// rewritten into safe `/in/linked/` relative paths inside a sealed farm copy.
#[cfg(feature = "farm")]
const REWRITABLE_ASSET_FIELDS: [(&str, &str); 18] = [
    ("Image", "name"),
    ("Image", "filepath"),
    ("ImageView", "filepath"),
    ("Library", "name"),
    ("Library", "filepath"),
    ("bSound", "name"),
    ("bSound", "filepath"),
    ("VFont", "name"),
    ("VFont", "filepath"),
    ("Volume", "filepath"),
    ("MovieClip", "name"),
    ("MovieClip", "filepath"),
    ("CacheFile", "filepath"),
    ("CacheFileLayer", "filepath"),
    ("CustomDataExternal", "filename"),
    ("CustomDataExternal", "filepath"),
    ("MeshCacheModifierData", "filepath"),
    ("NodeShaderTexIES", "filepath"),
];

/// Host-path metadata fields scrubbed (zero-filled) when sealing a linked farm
/// bundle so Home paths never travel to remote workers inside `.blend` headers.
#[cfg(feature = "farm")]
const SCRUBBED_HOST_PATH_FIELDS: [(&str, &str); 5] = [
    ("FileGlobal", "filepath"),
    ("FileGlobal", "filename"),
    ("Library", "filepath_abs"),
    ("Library", "name_abs"),
    ("ImagePackedFile", "filepath"),
];

/// Context for resolving `Library` (`ID_LI`) DAG edges across `.sealed.blend`
/// and every linked `.blend` library (saved overrides, diamond dependencies,
/// and symlinked prefixes like macOS `/var` vs `/private/var`).
#[cfg(feature = "farm")]
pub(crate) struct LibraryRewriteContext<'a> {
    pub owner_blends: &'a [std::path::PathBuf],
    pub owner_slot: &'a str,
    pub library_slots: &'a BTreeMap<std::path::PathBuf, String>,
}

/// Stream `bytes` (an uncompressed `.blend`, optionally followed by a `BAFLUID1`
/// suffix after `ENDB`) into `out`, rewriting any matching external asset path
/// fields in-place to the same fixed `char[N]` width (and scrubbing host-path
/// header fields) so zero offsets change and gigabyte `.blend` files need no
/// full-file copy in memory. Fails closed if any required rewrite key in
/// `rewrites` matched 0 SDNA fields.
#[cfg(feature = "farm")]
pub(crate) fn copy_with_rewritten_paths(
    bytes: &[u8],
    rewrites: &BTreeMap<String, String>,
    library_ctx: Option<&LibraryRewriteContext<'_>>,
    out: &mut impl std::io::Write,
) -> Result<usize, String> {
    let file = bytes.get(0..17).ok_or("not a .blend file")?;
    if &file[..7] != b"BLENDER" {
        return Err("not a .blend file".into());
    }
    let (mut pos, large) = match file[7] {
        b'-' if file[8] == b'v' => (12usize, false),
        b'1' if &file[7..13] == b"17-01v" => (17usize, true),
        _ => return Err("unsupported .blend header (needs 64-bit little endian)".into()),
    };
    let head = if large { 32usize } else { 24usize };
    let mut dna_slice: Option<&[u8]> = None;
    let mut records: Vec<(usize, usize, usize, usize)> = Vec::new();
    loop {
        let h = bytes.get(pos..pos + head).ok_or("truncated .blend file")?;
        let code: [u8; 4] = h[..4].try_into().map_err(|_| "missing block code")?;
        let (sdna, len, nr) = if large {
            (
                read_u32(h, 4).unwrap() as usize,
                read_u64(h, 16).unwrap() as usize,
                read_u64(h, 24).unwrap() as usize,
            )
        } else {
            (
                read_u32(h, 16).unwrap() as usize,
                read_u32(h, 4).unwrap() as usize,
                read_u32(h, 20).unwrap() as usize,
            )
        };
        pos += head;
        if &code == b"ENDB" {
            break;
        }
        let end = pos.checked_add(len).ok_or("bad block length")?;
        let data = bytes.get(pos..end).ok_or("truncated .blend block")?;
        if &code == b"DNA1" {
            dna_slice = Some(data);
        } else if !matches!(&code, b"REND" | b"TEST") && nr > 0 {
            records.push((pos, sdna, len, nr));
        }
        pos = end;
    }

    let dna = Sdna::parse(dna_slice.ok_or("missing SDNA")?).ok_or("invalid SDNA")?;
    struct PathField {
        off: usize,
        len: usize,
        scrub: bool,
    }
    let mut fields_by_sdna: HashMap<usize, (usize, Vec<PathField>)> = HashMap::new();
    for (fields, scrub) in [
        (&REWRITABLE_ASSET_FIELDS[..], false),
        (&SCRUBBED_HOST_PATH_FIELDS[..], true),
    ] {
        for &(st, field) in fields {
            if let Some(&sdna_idx) = dna.struct_by_type.get(st)
                && let Some(size) = dna.struct_size(st)
                && size > 0
                && let Some((off, len)) = dna.member(st, &[field])
                && len >= 64
            {
                let entry = fields_by_sdna
                    .entry(sdna_idx)
                    .or_insert_with(|| (size, Vec::new()));
                if !entry.1.iter().any(|f| f.off == off && f.len == len) {
                    entry.1.push(PathField { off, len, scrub });
                }
            }
        }
    }

    // Build normalized lookup table mapping slash-normalized raw string -> (original_key, target).
    let mut norm_lookup: HashMap<String, (&str, &str)> = HashMap::with_capacity(rewrites.len());
    for (k, v) in rewrites {
        norm_lookup.insert(k.replace('\\', "/"), (k.as_str(), v.as_str()));
    }
    let mut matched_keys: BTreeSet<&str> = BTreeSet::new();

    let mut patches: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    for (block_start, sdna_idx, block_len, nr) in records {
        let Some((struct_size, fields)) = fields_by_sdna.get(&sdna_idx) else {
            continue;
        };
        let is_library_struct = dna.struct_name(sdna_idx) == "Library";
        for i in 0..nr {
            let elem_off = i.saturating_mul(*struct_size);
            if elem_off.saturating_add(*struct_size) > block_len {
                break;
            }
            for field in fields {
                let (off, flen, scrub) = (field.off, field.len, field.scrub);
                let abs_off = block_start + elem_off + off;
                let Some(slice) = bytes.get(abs_off..abs_off + flen) else {
                    continue;
                };
                let raw_bytes = c_str(slice);
                if raw_bytes.is_empty() {
                    continue;
                }
                if scrub {
                    patches.push((abs_off, flen, vec![0u8; flen]));
                    continue;
                }
                if rewrites.is_empty() && (!is_library_struct || library_ctx.is_none()) {
                    continue;
                }
                let Ok(raw_str) = std::str::from_utf8(raw_bytes) else {
                    if is_library_struct && library_ctx.is_some() {
                        patches.push((abs_off, flen, vec![0u8; flen]));
                    }
                    continue;
                };
                let direct_hit = rewrites
                    .get_key_value(raw_str)
                    .map(|(k, v)| (k.as_str(), v.as_str()))
                    .or_else(|| {
                        let norm = raw_str.replace('\\', "/");
                        norm_lookup.get(&norm).copied()
                    });
                if let Some((key, target)) = direct_hit {
                    // Empty rewrites are the precise missing-profile fallback;
                    // another datablock may happen to contain the same string.
                    if target.is_empty() && dna.struct_name(sdna_idx) != "NodeShaderTexIES" {
                        continue;
                    }
                    if target.len() + 1 > flen {
                        return Err("rewritten asset path exceeds .blend field width".into());
                    }
                    matched_keys.insert(key);
                    let mut buf = vec![0u8; flen];
                    buf[..target.len()].copy_from_slice(target.as_bytes());
                    patches.push((abs_off, flen, buf));
                    continue;
                }
                if is_library_struct && let Some(ctx) = library_ctx {
                    let resolved_slot = ctx.owner_blends.iter().find_map(|owner_blend| {
                        let resolved =
                            crate::render_inputs::resolve_export_path(raw_str, owner_blend)?;
                        let canon = crate::render_export::check_home_asset(&resolved, true).ok()?;
                        ctx.library_slots.get(&canon)
                    });
                    if let Some(target_slot) = resolved_slot {
                        if crate::render_export::native_relative_slot(ctx.owner_slot, raw_str)
                            .as_deref()
                            != Some(target_slot.as_str())
                        {
                            let target = crate::render_export::relative_blender_path(
                                ctx.owner_slot,
                                target_slot,
                            );
                            if target.len() + 1 > flen {
                                return Err(
                                    "rewritten library DAG path exceeds .blend field width".into(),
                                );
                            }
                            let mut buf = vec![0u8; flen];
                            buf[..target.len()].copy_from_slice(target.as_bytes());
                            patches.push((abs_off, flen, buf));
                        }
                    } else {
                        // Every bundled library is in `ctx.library_slots`; any unmatched `ID_LI`
                        // is an unbundled/dead stub and is scrubbed unconditionally so private
                        // host paths or directory names can never leak to remote workers.
                        patches.push((abs_off, flen, vec![0u8; flen]));
                    }
                }
            }
        }
    }

    if matched_keys.len() != rewrites.len() {
        return Err("one or more planned external asset paths did not match .blend SDNA".into());
    }

    patches.sort_unstable_by_key(|(off, _, _)| *off);
    let mut cursor = 0usize;
    let count = patches.len();
    for (abs_off, flen, buf) in patches {
        if abs_off < cursor {
            return Err("overlapping .blend path patch".into());
        }
        if abs_off > cursor {
            out.write_all(&bytes[cursor..abs_off])
                .map_err(|e| e.to_string())?;
        }
        out.write_all(&buf).map_err(|e| e.to_string())?;
        cursor = abs_off + flen;
    }
    if cursor < bytes.len() {
        out.write_all(&bytes[cursor..]).map_err(|e| e.to_string())?;
    }
    Ok(count)
}

