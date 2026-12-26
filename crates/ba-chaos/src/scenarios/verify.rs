//! Lightweight binary-format and image-integrity checks shared by chaos
//! scenarios (OpenEXR v2 header, PNG dimensions/non-blank, ISO BMFF MP4 boxes).

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

pub const EXR_MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];
/// OpenEXR `ZIP_COMPRESSION` (16 scanlines per block).
pub const EXR_COMPRESSION_ZIP16: u8 = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExrHeader {
    pub width: u32,
    pub height: u32,
    pub compression: u8,
    pub channels: Vec<String>,
}

fn read_cstr<'a>(data: &'a [u8], pos: &mut usize) -> Result<&'a str> {
    let start = *pos;
    ensure!(start < data.len(), "truncated EXR header string");
    let rel = data[start..]
        .iter()
        .position(|&b| b == 0)
        .context("unterminated EXR header string")?;
    *pos = start + rel + 1;
    std::str::from_utf8(&data[start..start + rel]).context("invalid UTF-8 in EXR header")
}

/// Parse the first-part header of an OpenEXR v2 file without pulling in an
/// extra decoder crate.
pub fn parse_exr_header(data: &[u8]) -> Result<ExrHeader> {
    ensure!(
        data.len() >= 8 && data.starts_with(&EXR_MAGIC),
        "missing OpenEXR magic"
    );
    ensure!(data[4] == 2, "expected OpenEXR v2, got {}", data[4]);
    let mut pos = 8;
    let mut channels = None;
    let mut compression = None;
    let mut dims = None;
    while pos < data.len() && data[pos] != 0 {
        let name = read_cstr(data, &mut pos)?;
        let ty = read_cstr(data, &mut pos)?;
        ensure!(pos + 4 <= data.len(), "truncated EXR attribute size");
        let size = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        ensure!(
            pos.checked_add(size).is_some_and(|end| end <= data.len()),
            "truncated EXR attribute {name}"
        );
        let val = &data[pos..pos + size];
        pos += size;
        match (name, ty) {
            ("channels", "chlist") => {
                let mut cpos = 0;
                let mut list = Vec::new();
                while cpos < val.len() && val[cpos] != 0 {
                    list.push(read_cstr(val, &mut cpos)?.to_owned());
                    ensure!(cpos + 16 <= val.len(), "truncated EXR channel entry");
                    cpos += 16;
                }
                channels = Some(list);
            }
            ("compression", "compression") if val.len() == 1 => {
                compression = Some(val[0]);
            }
            ("dataWindow", "box2i") if val.len() == 16 => {
                let x_min = i32::from_le_bytes(val[0..4].try_into().unwrap());
                let y_min = i32::from_le_bytes(val[4..8].try_into().unwrap());
                let x_max = i32::from_le_bytes(val[8..12].try_into().unwrap());
                let y_max = i32::from_le_bytes(val[12..16].try_into().unwrap());
                ensure!(x_max >= x_min && y_max >= y_min, "invalid EXR dataWindow");
                let w = u32::try_from(i64::from(x_max) - i64::from(x_min) + 1)?;
                let h = u32::try_from(i64::from(y_max) - i64::from(y_min) + 1)?;
                dims = Some((w, h));
            }
            _ => {}
        }
    }
    let (width, height) = dims.context("EXR header missing dataWindow")?;
    Ok(ExrHeader {
        width,
        height,
        compression: compression.context("EXR header missing compression")?,
        channels: channels.context("EXR header missing channels")?,
    })
}

/// Verify an OpenEXR file has the expected RGBA channel layout, exact
/// dimensions, and (when `require_zip16` is set) ZIP16 compression.
/// Returns `(header, sha256_hex)`.
pub fn verify_exr_channels(
    path: &Path,
    expected: (u32, u32),
    expected_channels: &[&str],
    require_zip16: bool,
) -> Result<(ExrHeader, String)> {
    let data = fs::read(path).with_context(|| format!("read EXR {}", path.display()))?;
    let hdr = parse_exr_header(&data).with_context(|| format!("parse EXR {}", path.display()))?;
    ensure!(
        (hdr.width, hdr.height) == expected,
        "EXR {} dimensions {:?} != expected {:?}",
        path.display(),
        (hdr.width, hdr.height),
        expected
    );
    ensure!(
        hdr.channels.len() == expected_channels.len()
            && hdr
                .channels
                .iter()
                .map(String::as_str)
                .eq(expected_channels.iter().copied()),
        "EXR {} channels {:?} != {:?}",
        path.display(),
        hdr.channels,
        expected_channels
    );
    if require_zip16 {
        ensure!(
            hdr.compression == EXR_COMPRESSION_ZIP16,
            "EXR {} compression {} != ZIP16 ({EXR_COMPRESSION_ZIP16})",
            path.display(),
            hdr.compression
        );
    }
    Ok((hdr, sha256_hex(&data)))
}

/// Verify an OpenEXR file has `beauty.{R,G,B,A}` channels, exact dimensions,
/// and (when `require_zip16` is set) ZIP16 compression. Returns SHA-256 hex.
pub fn verify_beauty_exr(
    path: &Path,
    expected: (u32, u32),
    require_zip16: bool,
) -> Result<(ExrHeader, String)> {
    verify_exr_channels(
        path,
        expected,
        &["beauty.A", "beauty.B", "beauty.G", "beauty.R"],
        require_zip16,
    )
}

/// Verify a PNG file decodes with optional expected dimensions and is not a
/// flat/blank image. Returns SHA-256 hex.
pub fn verify_png(path: &Path, expected: Option<(u32, u32)>, non_blank: bool) -> Result<String> {
    let data = fs::read(path).with_context(|| format!("read PNG {}", path.display()))?;
    ensure!(
        data.starts_with(b"\x89PNG\r\n\x1a\n"),
        "missing PNG signature in {}",
        path.display()
    );
    let img = image::load_from_memory_with_format(&data, image::ImageFormat::Png)
        .with_context(|| format!("decode PNG {}", path.display()))?;
    if let Some((w, h)) = expected {
        ensure!(
            (img.width(), img.height()) == (w, h),
            "PNG {} dimensions {}x{} != {w}x{h}",
            path.display(),
            img.width(),
            img.height()
        );
    }
    if non_blank {
        let rgb = img.to_rgb8();
        let mut min_v = 255u8;
        let mut max_v = 0u8;
        for &b in rgb.as_raw() {
            min_v = min_v.min(b);
            max_v = max_v.max(b);
        }
        ensure!(
            max_v > min_v && max_v > 8,
            "PNG {} appears blank (min={min_v}, max={max_v})",
            path.display()
        );
    }
    Ok(sha256_hex(&data))
}

/// Verify an ISO BMFF MP4 file contains valid `ftyp`, `moov`, and non-empty
/// `mdat` top-level boxes. Returns `(file_bytes, mdat_payload_bytes)`.
pub fn verify_mp4_boxes(path: &Path) -> Result<(u64, u64)> {
    let data = fs::read(path).with_context(|| format!("read MP4 {}", path.display()))?;
    ensure!(data.len() >= 16, "MP4 {} too small", path.display());
    let mut pos = 0usize;
    let mut saw_ftyp = false;
    let mut saw_moov = false;
    let mut mdat_bytes = 0u64;
    while pos < data.len() {
        ensure!(pos + 8 <= data.len(), "truncated MP4 box header at {pos}");
        let size32 = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
        let kind = &data[pos + 4..pos + 8];
        let (box_size, header_len) = match size32 {
            0 => ((data.len() - pos) as u64, 8u64),
            1 => {
                ensure!(pos + 16 <= data.len(), "truncated MP4 largesize at {pos}");
                (
                    u64::from_be_bytes(data[pos + 8..pos + 16].try_into().unwrap()),
                    16u64,
                )
            }
            n => (u64::from(n), 8u64),
        };
        ensure!(
            box_size >= header_len && (pos as u64) + box_size <= data.len() as u64,
            "invalid MP4 box size {box_size} at {pos}"
        );
        match kind {
            b"ftyp" => {
                ensure!(pos == 0, "MP4 ftyp must be the first box");
                saw_ftyp = true;
            }
            b"moov" => saw_moov = true,
            b"mdat" => mdat_bytes += box_size - header_len,
            _ => {}
        }
        pos += usize::try_from(box_size)?;
    }
    if !saw_ftyp || !saw_moov || mdat_bytes == 0 {
        bail!(
            "MP4 {} missing required boxes (ftyp={saw_ftyp}, moov={saw_moov}, mdat_bytes={mdat_bytes})",
            path.display()
        );
    }
    Ok((data.len() as u64, mdat_bytes))
}

pub fn sha256_hex(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

/// Redact any bearer ticket tokens from CLI stdout/stderr before surfacing a
/// diagnostic error.
pub fn redact_output(stdout: &str, stderr: &str) -> String {
    let raw = if !stderr.trim().is_empty() {
        stderr.trim()
    } else {
        stdout.trim()
    };
    if raw.contains("bkt1_") || raw.contains("bakuwrk") {
        return "redacted ticket output".into();
    }
    raw.chars()
        .take(600)
        .collect::<String>()
        .replace(['\r', '\n'], " | ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_attr(buf: &mut Vec<u8>, name: &str, ty: &str, val: &[u8]) {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(ty.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(val.len() as u32).to_le_bytes());
        buf.extend_from_slice(val);
    }

    #[test]
    fn parses_valid_exr_v2_header_and_rejects_bad_magic() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&EXR_MAGIC);
        buf.extend_from_slice(&[2, 0, 0, 0]);
        let mut chlist = Vec::new();
        for ch in ["beauty.A", "beauty.B", "beauty.G", "beauty.R"] {
            chlist.extend_from_slice(ch.as_bytes());
            chlist.push(0);
            chlist.extend_from_slice(&[0u8; 16]);
        }
        chlist.push(0);
        push_attr(&mut buf, "channels", "chlist", &chlist);
        push_attr(&mut buf, "compression", "compression", &[EXR_COMPRESSION_ZIP16]);
        let mut dw = Vec::new();
        for v in [0i32, 0, 63, 47] {
            dw.extend_from_slice(&v.to_le_bytes());
        }
        push_attr(&mut buf, "dataWindow", "box2i", &dw);
        buf.push(0);

        let hdr = parse_exr_header(&buf).unwrap();
        assert_eq!((hdr.width, hdr.height), (64, 48));
        assert_eq!(hdr.compression, EXR_COMPRESSION_ZIP16);
        assert_eq!(
            hdr.channels,
            vec!["beauty.A", "beauty.B", "beauty.G", "beauty.R"]
        );

        buf[0] = 0;
        assert!(parse_exr_header(&buf).is_err());
    }

    #[test]
    fn verifies_mp4_boxes_and_rejects_empty_mdat() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("ok.mp4");
        let mut data = Vec::new();
        data.extend_from_slice(&16u32.to_be_bytes());
        data.extend_from_slice(b"ftypisom\0\0\0\0");
        data.extend_from_slice(&12u32.to_be_bytes());
        data.extend_from_slice(b"moov\0\0\0\0");
        data.extend_from_slice(&12u32.to_be_bytes());
        data.extend_from_slice(b"mdat1234");
        fs::write(&p, &data).unwrap();
        assert_eq!(verify_mp4_boxes(&p).unwrap(), (40, 4));

        let bad = dir.path().join("empty.mp4");
        let mut bad_data = data[..28].to_vec();
        bad_data.extend_from_slice(&8u32.to_be_bytes());
        bad_data.extend_from_slice(b"mdat");
        fs::write(&bad, &bad_data).unwrap();
        assert!(verify_mp4_boxes(&bad).is_err());
    }
}