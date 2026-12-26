//! Blender's PC2 mesh-cache format. Geometry Nodes samples the carrier into
//! CURVES. All numeric data is explicitly little-endian and frame-major.
use crate::{Error, POINTS};
use std::io::Write;

pub struct PointCache<W> {
    out: W,
    count: usize,
    left: u32,
}

impl<W: Write> PointCache<W> {
    pub fn new(out: W, guides: usize, frames: u32) -> Result<Self, Error> {
        let Some(count) = guides.checked_mul(POINTS) else {
            return Err(Error::Invalid("invalid PC2 dimensions"));
        };
        if guides == 0 || frames == 0 || frames > i32::MAX as u32 {
            return Err(Error::Invalid("invalid PC2 dimensions"));
        }
        Self::new_points(out, count, frames)
    }
    pub fn new_points(mut out: W, count: usize, frames: u32) -> Result<Self, Error> {
        if count == 0
            || u32::try_from(count).is_err()
            || frames == 0
            || frames > i32::MAX as u32
        {
            return Err(Error::Invalid("invalid PC2 shape"));
        }
        out.write_all(b"POINTCACHE2\0")?;
        for x in [1u32, count as u32, 0, 1f32.to_bits(), frames] {
            out.write_all(&x.to_le_bytes())?;
        }
        Ok(Self {
            out,
            count,
            left: frames,
        })
    }
    pub fn write_frame(&mut self, values: &[[f32; 3]]) -> Result<(), Error> {
        if self.left == 0
            || values.len() != self.count
            || !values.iter().flatten().all(|v| v.is_finite())
        {
            return Err(Error::Invalid("invalid PC2 frame"));
        }
        #[cfg(target_endian = "little")]
        self.out.write_all(bytemuck::cast_slice(values))?;
        #[cfg(target_endian = "big")]
        for v in values.iter().flatten() {
            self.out.write_all(&v.to_le_bytes())?;
        }
        self.left -= 1;
        Ok(())
    }
    pub fn finish(mut self) -> Result<W, Error> {
        if self.left != 0 {
            return Err(Error::Invalid("incomplete PC2 sequence"));
        }
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Bind the ordered material stream to its input packet. Byte count or
/// PC2 dimensions alone cannot distinguish equal-size actors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheKey {
    pub request: [u8; 32],
    pub data: [u8; 32],
    pub points: u32,
    pub frames: u32,
}
impl CacheKey {
    pub fn inspect(packet: &[u8], file: &[u8]) -> Result<Self, Error> {
        use sha2::{Digest, Sha256};
        if file.len() < 32 || &file[..12] != b"POINTCACHE2\0" {
            return Err(Error::Invalid("wrong cache signature"));
        }
        let word = |k: usize| u32::from_le_bytes(file[k..k + 4].try_into().unwrap());
        let (points, frames) = (word(16), word(28));
        if word(12) != 1
            || word(20) != 0
            || word(24) != 1f32.to_bits()
            || points == 0
            || frames == 0
            || frames > i32::MAX as u32
            || u64::from(points)
                .checked_mul(12)
                .and_then(|v| v.checked_mul(u64::from(frames)))
                .and_then(|v| v.checked_add(32))
                != Some(file.len() as u64)
            || file[32..]
                .as_chunks::<4>()
                .0
                .iter()
                .any(|v| !f32::from_le_bytes(*v).is_finite())
        {
            return Err(Error::Invalid("invalid or nonfinite PC2 payload"));
        }
        Ok(Self {
            request: Sha256::digest(packet).into(),
            data: Sha256::digest(file).into(),
            points,
            frames,
        })
    }
    pub fn verify(&self, packet: &[u8], file: &[u8]) -> Result<(), Error> {
        if &Self::inspect(packet, file)? != self {
            return Err(Error::Invalid("take identity mismatch"));
        }
        Ok(())
    }
}
