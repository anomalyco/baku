//! A saved .blend stream, read by ranges or borrowed directly from a parsed
//! `ba_data_abi::blend::Blend` without materializing its copy-on-write overlay.

use std::borrow::Cow;
use std::ops::Range;

enum Inner<'a> {
    Bytes(&'a [u8]),
    Blend(&'a ba_data_abi::blend::Blend<'a>),
}

pub struct ExactSave<'a> {
    inner: Inner<'a>,
}

impl<'a> ExactSave<'a> {
    /// Borrow block headers and payloads directly from a parsed `Blend`
    /// without calling `Blend::as_bytes()` or populating `materialized_bytes`.
    pub fn from_blend(blend: &'a ba_data_abi::blend::Blend<'a>) -> Self {
        Self {
            inner: Inner::Blend(blend),
        }
    }

    pub(super) fn as_blend(&self) -> Option<&'a ba_data_abi::blend::Blend<'a>> {
        match self.inner {
            Inner::Blend(blend) => Some(blend),
            Inner::Bytes(_) => None,
        }
    }

    /// Read a header or block; None for a range the stream does not hold.
    pub fn get(&self, range: Range<usize>) -> Option<Cow<'_, [u8]>> {
        match self.inner {
            Inner::Bytes(bytes) => bytes.get(range).map(Cow::Borrowed),
            Inner::Blend(_) => None,
        }
    }
}

impl<'a> From<&'a [u8]> for ExactSave<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self {
            inner: Inner::Bytes(bytes),
        }
    }
}