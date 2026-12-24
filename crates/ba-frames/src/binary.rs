//! Packed, versioned, little-endian binary formats for `ba-frames` keys,
//! receipts (`BAFR0001`), manifests (`BAFM0001`), and run reports (`BAFP0001`).
//! Zero JSON is emitted or parsed here.
use crate::{FrameFormat, Frozen, Manifest, Receipt, Report};
use anyhow::{Context, Result, bail, ensure};
use ba_imaging::ImageStats;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const RECEIPT_MAGIC: [u8; 8] = *b"BAFR0001";
pub const MANIFEST_MAGIC: [u8; 8] = *b"BAFM0001";
pub const REPORT_MAGIC: [u8; 8] = *b"BAFP0001";
pub const RECEIPT_VERSION: u32 = 1;
pub const MANIFEST_VERSION: u32 = 1;
pub const REPORT_VERSION: u32 = 1;
/// Exact encoded byte size of one `BAFR0001` receipt.
pub const RECEIPT_BYTES: usize = 8 + 4 + 4 + 4 + 8 + 32 + 32 + 32 + 8 + 20;

pub const RECEIPT_EXT: &str = "bfr";
pub const MANIFEST_FILE: &str = "frames.bfm";
pub const REPORT_FILE: &str = "frame-report.bfrp";

/// Deterministic packed little-endian SHA-256 key builder (zero JSON).
pub struct KeyHasher(Sha256);

impl KeyHasher {
    pub fn new(domain: &str) -> Self {
        #[cfg(feature = "test-hooks")]
        crate::HASH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut h = Sha256::new();
        h.update(domain.as_bytes());
        h.update([0]);
        Self(h)
    }

    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.0.update([v]);
        self
    }

    pub fn bool(&mut self, v: bool) -> &mut Self {
        self.u8(u8::from(v))
    }

    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.0.update(v.to_le_bytes());
        self
    }

    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.update(v.to_le_bytes());
        self
    }

    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.0.update(v.to_le_bytes());
        self
    }

    pub fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.u64(v.len() as u64);
        self.0.update(v);
        self
    }

    pub fn str(&mut self, v: &str) -> &mut Self {
        self.bytes(v.as_bytes())
    }

    pub fn opt_str(&mut self, v: Option<&str>) -> &mut Self {
        match v {
            Some(s) => {
                self.u8(1);
                self.str(s)
            }
            None => self.u8(0),
        }
    }

    pub fn opt_i32(&mut self, v: Option<i32>) -> &mut Self {
        match v {
            Some(n) => {
                self.u8(1);
                self.i32(n)
            }
            None => self.u8(0),
        }
    }

    pub fn opt_bool(&mut self, v: Option<bool>) -> &mut Self {
        match v {
            Some(b) => {
                self.u8(1);
                self.bool(b)
            }
            None => self.u8(0),
        }
    }

    pub fn finish_hex(self) -> String {
        format!("{:x}", self.0.finalize())
    }
}

fn hex_to_32(s: &str) -> Result<[u8; 32]> {
    ensure!(s.len() == 64, "expected 64-char hex digest, got {}", s.len());
    let mut out = [0u8; 32];
    let b = s.as_bytes();
    let nibble = |c: u8| -> Result<u8> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => bail!("invalid hex digit in digest"),
        }
    };
    for i in 0..32 {
        out[i] = (nibble(b[i * 2])? << 4) | nibble(b[i * 2 + 1])?;
    }
    Ok(out)
}

fn hex_from_32(bytes: &[u8; 32]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 0x0f) as usize] as char);
    }
    out
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("binary offset overflow")?;
        let slice = self.buf.get(self.pos..end).context("truncated binary record")?;
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => bail!("invalid binary bool {v}"),
        }
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn f32(&mut self) -> Result<f32> {
        let v = f32::from_le_bytes(self.take(4)?.try_into()?);
        ensure!(v.is_finite(), "non-finite float in binary record");
        Ok(v)
    }

    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }

    fn str(&mut self) -> Result<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .context("invalid UTF-8 in binary record")
    }

    fn opt_str(&mut self) -> Result<Option<String>> {
        if self.bool()? {
            Ok(Some(self.str()?))
        } else {
            Ok(None)
        }
    }

    fn finish(&self) -> Result<()> {
        ensure!(
            self.pos == self.buf.len(),
            "trailing bytes in binary record ({} > {})",
            self.buf.len(),
            self.pos
        );
        Ok(())
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let len = u32::try_from(s.len()).context("string exceeds u32 length")?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn push_opt_str(out: &mut Vec<u8>, s: Option<&str>) -> Result<()> {
    match s {
        Some(v) => {
            out.push(1);
            push_str(out, v)
        }
        None => {
            out.push(0);
            Ok(())
        }
    }
}

fn write_receipt_into(out: &mut Vec<u8>, r: &Receipt) -> Result<()> {
    let key = hex_to_32(&r.key)?;
    let blob = hex_to_32(&r.blob)?;
    let pixels = hex_to_32(&r.pixels)?;
    out.extend_from_slice(&RECEIPT_MAGIC);
    out.extend_from_slice(&RECEIPT_VERSION.to_le_bytes());
    out.push(r.format.tag());
    out.push(r.depth);
    out.push(u8::from(r.alpha));
    out.push(u8::from(r.stats.is_blank));
    out.extend_from_slice(&r.frame.to_le_bytes());
    out.extend_from_slice(&r.bytes.to_le_bytes());
    out.extend_from_slice(&key);
    out.extend_from_slice(&blob);
    out.extend_from_slice(&pixels);
    out.extend_from_slice(&r.stats.width.to_le_bytes());
    out.extend_from_slice(&r.stats.height.to_le_bytes());
    for v in [
        r.stats.mean_luma,
        r.stats.min_luma,
        r.stats.max_luma,
        r.stats.std_luma,
        r.stats.clipped_pct,
    ] {
        ensure!(v.is_finite(), "non-finite stat in receipt");
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

fn read_receipt_from(rd: &mut Reader<'_>) -> Result<Receipt> {
    ensure!(rd.arr::<8>()? == RECEIPT_MAGIC, "bad receipt magic");
    let ver = rd.u32()?;
    ensure!(ver == RECEIPT_VERSION, "unsupported receipt version {ver}");
    let format = FrameFormat::from_tag(rd.u8()?)?;
    let depth = rd.u8()?;
    let alpha = rd.bool()?;
    let is_blank = rd.bool()?;
    let frame = rd.i32()?;
    let bytes = rd.u64()?;
    let key = hex_from_32(&rd.arr::<32>()?);
    let blob = hex_from_32(&rd.arr::<32>()?);
    let pixels = hex_from_32(&rd.arr::<32>()?);
    let width = rd.u32()?;
    let height = rd.u32()?;
    let mean_luma = rd.f32()?;
    let min_luma = rd.f32()?;
    let max_luma = rd.f32()?;
    let std_luma = rd.f32()?;
    let clipped_pct = rd.f32()?;
    Ok(Receipt {
        frame,
        key,
        blob,
        pixels,
        bytes,
        depth,
        alpha,
        format,
        stats: ImageStats {
            width,
            height,
            mean_luma,
            min_luma,
            max_luma,
            std_luma,
            clipped_pct,
            is_blank,
        },
    })
}

pub fn encode_receipt(r: &Receipt) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(RECEIPT_BYTES);
    write_receipt_into(&mut out, r)?;
    debug_assert_eq!(out.len(), RECEIPT_BYTES);
    Ok(out)
}

pub fn decode_receipt(bytes: &[u8]) -> Result<Receipt> {
    ensure!(bytes.len() == RECEIPT_BYTES, "invalid receipt length");
    let mut rd = Reader::new(bytes);
    let r = read_receipt_from(&mut rd)?;
    rd.finish()?;
    Ok(r)
}

pub fn encode_manifest(m: &Manifest) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(128 + m.frames.len() * RECEIPT_BYTES);
    out.extend_from_slice(&MANIFEST_MAGIC);
    out.extend_from_slice(&MANIFEST_VERSION.to_le_bytes());
    push_str(&mut out, &m.frozen.scene)?;
    push_str(&mut out, &m.frozen.renderer)?;
    out.extend_from_slice(&m.frozen.size[0].to_le_bytes());
    out.extend_from_slice(&m.frozen.size[1].to_le_bytes());
    out.push(m.frozen.file_format.tag());
    push_opt_str(&mut out, m.frozen.camera.as_deref())?;
    let pass_count = u32::try_from(m.frozen.passes.len()).context("pass count overflow")?;
    out.extend_from_slice(&pass_count.to_le_bytes());
    for p in &m.frozen.passes {
        push_str(&mut out, p)?;
    }
    let map_count = u32::try_from(m.frozen.mapped.len()).context("mapped count overflow")?;
    out.extend_from_slice(&map_count.to_le_bytes());
    for (&f, h) in &m.frozen.mapped {
        out.extend_from_slice(&f.to_le_bytes());
        push_str(&mut out, h)?;
    }
    let frame_count = u32::try_from(m.frames.len()).context("frame count overflow")?;
    out.extend_from_slice(&frame_count.to_le_bytes());
    for r in &m.frames {
        write_receipt_into(&mut out, r)?;
    }
    Ok(out)
}

pub fn decode_manifest(bytes: &[u8]) -> Result<Manifest> {
    let mut rd = Reader::new(bytes);
    ensure!(rd.arr::<8>()? == MANIFEST_MAGIC, "bad manifest magic");
    let ver = rd.u32()?;
    ensure!(ver == MANIFEST_VERSION, "unsupported manifest version {ver}");
    let scene = rd.str()?;
    let renderer = rd.str()?;
    let size = [rd.u32()?, rd.u32()?];
    let file_format = FrameFormat::from_tag(rd.u8()?)?;
    let camera = rd.opt_str()?;
    let pass_count = rd.u32()? as usize;
    ensure!(pass_count <= bytes.len() - rd.pos, "truncated pass list");
    let mut passes = Vec::with_capacity(pass_count);
    for _ in 0..pass_count {
        passes.push(rd.str()?);
    }
    let map_count = rd.u32()? as usize;
    ensure!(map_count <= (bytes.len() - rd.pos) / 8, "truncated mapped list");
    let mut mapped = BTreeMap::new();
    for _ in 0..map_count {
        let f = rd.i32()?;
        let h = rd.str()?;
        ensure!(mapped.insert(f, h).is_none(), "duplicate mapped frame {f}");
    }
    let frame_count = rd.u32()? as usize;
    ensure!(
        frame_count <= (bytes.len() - rd.pos) / RECEIPT_BYTES,
        "truncated manifest frames"
    );
    let mut frames = Vec::with_capacity(frame_count);
    for _ in 0..frame_count {
        frames.push(read_receipt_from(&mut rd)?);
    }
    rd.finish()?;
    Ok(Manifest {
        frozen: Frozen {
            scene,
            renderer,
            size,
            file_format,
            camera,
            passes,
            mapped,
        },
        frames,
    })
}

pub fn encode_report(r: &Report) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(8 + 4 + 40 + 4 + r.runs.len() * 12);
    out.extend_from_slice(&REPORT_MAGIC);
    out.extend_from_slice(&REPORT_VERSION.to_le_bytes());
    for n in [
        r.requested,
        r.hit_verified,
        r.rematerialized,
        r.rendered,
        r.rejected,
    ] {
        out.extend_from_slice(&(n as u64).to_le_bytes());
    }
    let count = u32::try_from(r.runs.len()).context("run count overflow")?;
    out.extend_from_slice(&count.to_le_bytes());
    for [a, b, s] in &r.runs {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
        out.extend_from_slice(&s.to_le_bytes());
    }
    Ok(out)
}

pub fn decode_report(bytes: &[u8]) -> Result<Report> {
    let mut rd = Reader::new(bytes);
    ensure!(rd.arr::<8>()? == REPORT_MAGIC, "bad report magic");
    let ver = rd.u32()?;
    ensure!(ver == REPORT_VERSION, "unsupported report version {ver}");
    let requested = usize::try_from(rd.u64()?).context("report count overflow")?;
    let hit_verified = usize::try_from(rd.u64()?).context("report count overflow")?;
    let rematerialized = usize::try_from(rd.u64()?).context("report count overflow")?;
    let rendered = usize::try_from(rd.u64()?).context("report count overflow")?;
    let rejected = usize::try_from(rd.u64()?).context("report count overflow")?;
    let count = rd.u32()? as usize;
    ensure!(count <= (bytes.len() - rd.pos) / 12, "truncated report runs");
    let mut runs = Vec::with_capacity(count);
    for _ in 0..count {
        runs.push([rd.i32()?, rd.i32()?, rd.i32()?]);
    }
    rd.finish()?;
    Ok(Report {
        requested,
        hit_verified,
        rematerialized,
        rendered,
        rejected,
        runs,
    })
}