//! Packed little-endian RPC codec matching `blood/ba-data/wire.blood`.
//! All lengths are `u64` LE (zero artificial 32-bit/size caps).

#[derive(Default)]
pub struct W {
    pub buf: Vec<u8>,
}

impl W {
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }
    #[inline]
    pub fn with_cap(n: usize) -> Self {
        Self {
            buf: Vec::with_capacity(n),
        }
    }
    #[inline]
    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    #[inline]
    pub fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }
    #[inline]
    pub fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    pub fn i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    pub fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    pub fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    pub fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    #[inline]
    pub fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    #[cfg(feature = "frames")]
    #[inline]
    pub fn raw(&mut self, bs: &[u8]) {
        self.buf.extend_from_slice(bs);
    }
    #[inline]
    pub fn bytes(&mut self, bs: &[u8]) {
        self.u64(bs.len() as u64);
        self.buf.extend_from_slice(bs);
    }
    #[inline]
    pub fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
    #[inline]
    #[allow(dead_code)]
    pub fn try_path(&mut self, p: &std::path::Path) -> Result<(), String> {
        let s = p
            .to_str()
            .ok_or_else(|| format!("path is not valid UTF-8: {}", p.display()))?;
        self.str(s);
        Ok(())
    }
    #[inline]
    pub fn opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.u8(1);
                self.str(v);
            }
            None => self.u8(0),
        }
    }
    #[inline]
    pub fn opt_u64(&mut self, v: Option<u64>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.u64(x);
            }
            None => self.u8(0),
        }
    }
    #[inline]
    pub fn opt_f32(&mut self, v: Option<f32>) {
        match v {
            Some(x) => {
                self.u8(1);
                self.f32(x);
            }
            None => self.u8(0),
        }
    }
    #[inline]
    pub fn f32_2(&mut self, v: [f32; 2]) {
        self.f32(v[0]);
        self.f32(v[1]);
    }
    #[inline]
    pub fn f32_3(&mut self, v: [f32; 3]) {
        self.f32(v[0]);
        self.f32(v[1]);
        self.f32(v[2]);
    }
    #[inline]
    pub fn f32_4(&mut self, v: [f32; 4]) {
        self.f32(v[0]);
        self.f32(v[1]);
        self.f32(v[2]);
        self.f32(v[3]);
    }
    #[inline]
    pub fn mat3(&mut self, m: &[[f32; 3]; 3]) {
        self.f32_3(m[0]);
        self.f32_3(m[1]);
        self.f32_3(m[2]);
    }
    #[inline]
    pub fn mat4(&mut self, m: &[[f32; 4]; 4]) {
        self.f32_4(m[0]);
        self.f32_4(m[1]);
        self.f32_4(m[2]);
        self.f32_4(m[3]);
    }
    #[inline]
    pub fn b4(&mut self, v: [u8; 4]) {
        self.buf.extend_from_slice(&v);
    }
    #[inline]
    pub fn b16(&mut self, v: [u8; 16]) {
        self.buf.extend_from_slice(&v);
    }
    #[inline]
    pub fn b32(&mut self, v: [u8; 32]) {
        self.buf.extend_from_slice(&v);
    }
    pub fn strs<S: AsRef<str>>(&mut self, xs: &[S]) {
        self.u64(xs.len() as u64);
        for s in xs {
            self.str(s.as_ref());
        }
    }
    pub fn u64s(&mut self, xs: &[u64]) {
        self.u64(xs.len() as u64);
        self.buf.reserve(xs.len() * 8);
        for &x in xs {
            self.u64(x);
        }
    }
    pub fn u32s(&mut self, xs: &[u32]) {
        self.u64(xs.len() as u64);
        self.buf.reserve(xs.len() * 4);
        for &x in xs {
            self.u32(x);
        }
    }
    pub fn i32s(&mut self, xs: &[i32]) {
        self.u64(xs.len() as u64);
        self.buf.reserve(xs.len() * 4);
        for &x in xs {
            self.i32(x);
        }
    }
    pub fn f32s(&mut self, xs: &[f32]) {
        self.u64(xs.len() as u64);
        self.buf.reserve(xs.len() * 4);
        for &x in xs {
            self.f32(x);
        }
    }
    pub fn f32_2s(&mut self, xs: &[[f32; 2]]) {
        self.u64(xs.len() as u64);
        self.buf.reserve(xs.len() * 8);
        for &x in xs {
            self.f32_2(x);
        }
    }
    pub fn f32_3s(&mut self, xs: &[[f32; 3]]) {
        self.u64(xs.len() as u64);
        self.buf.reserve(xs.len() * 12);
        for &x in xs {
            self.f32_3(x);
        }
    }
    pub fn f32_4s(&mut self, xs: &[[f32; 4]]) {
        self.u64(xs.len() as u64);
        self.buf.reserve(xs.len() * 16);
        for &x in xs {
            self.f32_4(x);
        }
    }
    pub fn bools(&mut self, xs: &[bool]) {
        self.u64(xs.len() as u64);
        self.buf.reserve(xs.len());
        for &x in xs {
            self.bool(x);
        }
    }
}

#[derive(Clone, Copy)]
pub struct R<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl<'a> R<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    #[inline]
    pub fn rem(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    #[inline]
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "ba_data payload offset overflow".to_owned())?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| "truncated ba_data payload".to_owned())?;
        self.pos = end;
        Ok(s)
    }
    #[inline]
    pub fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    #[inline]
    pub fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    #[inline]
    pub fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(format!("invalid ba_data bool {v}")),
        }
    }
    #[inline]
    pub fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    #[inline]
    pub fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    #[inline]
    pub fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    #[inline]
    pub fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    #[inline]
    pub fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    #[inline]
    pub fn usize(&mut self) -> Result<usize, String> {
        usize::try_from(self.u64()?).map_err(|_| "ba_data length exceeds usize".to_owned())
    }
    #[inline]
    pub fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    #[inline]
    pub fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }
    #[inline]
    pub fn bytes_ref(&mut self) -> Result<&'a [u8], String> {
        let n = self.usize()?;
        self.take(n)
    }
    #[inline]
    pub fn bytes(&mut self) -> Result<Vec<u8>, String> {
        Ok(self.bytes_ref()?.to_vec())
    }
    #[inline]
    pub fn str(&mut self) -> Result<String, String> {
        let bs = self.bytes_ref()?;
        std::str::from_utf8(bs)
            .map(str::to_owned)
            .map_err(|e| format!("invalid UTF-8 in ba_data str: {e}"))
    }
    #[inline]
    pub fn opt_str(&mut self) -> Result<Option<String>, String> {
        if self.bool()? {
            Ok(Some(self.str()?))
        } else {
            Ok(None)
        }
    }
    #[inline]
    pub fn opt_u64(&mut self) -> Result<Option<u64>, String> {
        if self.bool()? {
            Ok(Some(self.u64()?))
        } else {
            Ok(None)
        }
    }
    #[inline]
    pub fn opt_f32(&mut self) -> Result<Option<f32>, String> {
        if self.bool()? {
            Ok(Some(self.f32()?))
        } else {
            Ok(None)
        }
    }
    #[inline]
    pub fn f32_2(&mut self) -> Result<[f32; 2], String> {
        Ok([self.f32()?, self.f32()?])
    }
    #[inline]
    pub fn f32_3(&mut self) -> Result<[f32; 3], String> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }
    #[inline]
    pub fn f32_4(&mut self) -> Result<[f32; 4], String> {
        Ok([self.f32()?, self.f32()?, self.f32()?, self.f32()?])
    }
    #[inline]
    pub fn mat3(&mut self) -> Result<[[f32; 3]; 3], String> {
        Ok([self.f32_3()?, self.f32_3()?, self.f32_3()?])
    }
    #[inline]
    pub fn mat4(&mut self) -> Result<[[f32; 4]; 4], String> {
        Ok([self.f32_4()?, self.f32_4()?, self.f32_4()?, self.f32_4()?])
    }
    #[inline]
    pub fn b4(&mut self) -> Result<[u8; 4], String> {
        Ok(self.take(4)?.try_into().unwrap())
    }
    #[inline]
    pub fn b16(&mut self) -> Result<[u8; 16], String> {
        Ok(self.take(16)?.try_into().unwrap())
    }
    #[inline]
    pub fn b32(&mut self) -> Result<[u8; 32], String> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    pub fn count(&mut self, min_elem: usize) -> Result<usize, String> {
        let n = self.usize()?;
        if min_elem > 0 && n > self.rem() / min_elem {
            return Err("truncated ba_data list".to_owned());
        }
        Ok(n)
    }
    pub fn strs(&mut self) -> Result<Vec<String>, String> {
        let n = self.count(8)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.str()?);
        }
        Ok(out)
    }
    pub fn u64s(&mut self) -> Result<Vec<u64>, String> {
        let n = self.count(8)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u64()?);
        }
        Ok(out)
    }
    pub fn u32s(&mut self) -> Result<Vec<u32>, String> {
        let n = self.count(4)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u32()?);
        }
        Ok(out)
    }
    pub fn i32s(&mut self) -> Result<Vec<i32>, String> {
        let n = self.count(4)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.i32()?);
        }
        Ok(out)
    }
    pub fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.count(4)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32()?);
        }
        Ok(out)
    }
    pub fn f32_2s(&mut self) -> Result<Vec<[f32; 2]>, String> {
        let n = self.count(8)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32_2()?);
        }
        Ok(out)
    }
    pub fn f32_3s(&mut self) -> Result<Vec<[f32; 3]>, String> {
        let n = self.count(12)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32_3()?);
        }
        Ok(out)
    }
    pub fn f32_4s(&mut self) -> Result<Vec<[f32; 4]>, String> {
        let n = self.count(16)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32_4()?);
        }
        Ok(out)
    }
    pub fn bools(&mut self) -> Result<Vec<bool>, String> {
        let n = self.count(1)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.bool()?);
        }
        Ok(out)
    }
}