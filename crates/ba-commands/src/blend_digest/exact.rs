//! A saved .blend stream, read by ranges.

use std::borrow::Cow;
use std::ops::Range;

pub struct ExactSave<'a> {
    bytes: &'a [u8],
}

impl ExactSave<'_> {
    /// Read a header or block; None for a range the stream does not hold.
    pub fn get(&self, range: Range<usize>) -> Option<Cow<'_, [u8]>> {
        self.bytes.get(range).map(Cow::Borrowed)
    }
}

impl<'a> From<&'a [u8]> for ExactSave<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }
}
