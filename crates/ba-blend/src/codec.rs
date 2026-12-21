//! A byte-preserving block index. Payloads stay in file order; SDNA is
//! consulted only for typed access, never to reserialize unknown data.
use crate::{Block, Compression, Dna, Endian, Error, Header, Result, Value, compression};
use std::{borrow::Cow, collections::HashMap, io::Write, path::PathBuf};

pub struct Blend<'a> {
    header: Header,
    bytes: Cow<'a, [u8]>,
    blocks: Vec<Block>,
    index: HashMap<u64, usize>,
    unique_data: HashMap<u64, usize>,
    // Duplicate DATA addresses are meaningful only within the owning ID.
    scoped: HashMap<(usize, u64), usize>,
    owners: Vec<usize>,
    dna: Dna,
    evaluation: crate::scene::InstanceMode,
    root_bound: Option<PathBuf>,
}

impl<'a> Blend<'a> {
    /// Parse without a caller-imposed decompression limit.
    pub fn parse(input: &'a [u8]) -> Result<Self> {
        Self::parse_with_limit(input, usize::MAX)
    }

    pub fn parse_with_limit(input: &'a [u8], max_inflated: usize) -> Result<Self> {
        Self::index(compression::decode(input, max_inflated)?)
    }

    fn index(bytes: Cow<'a, [u8]>) -> Result<Self> {
        let header = Header::parse(&bytes)?;
        let mut offset = header.len_bytes();
        let mut blocks = Vec::new();
        let mut dna = None;
        let mut index = HashMap::new();
        let mut owners = Vec::new();
        let mut unique_data = HashMap::new();
        loop {
            let block = Block::parse(&bytes, offset, header)?;
            offset = block.start + block.len;
            let last = block.code == *b"ENDB";
            if last && (block.len != 0 || offset != bytes.len()) {
                return Err(Error::Invalid("bad end block"));
            }
            if block.code == *b"DNA1" {
                if dna.is_some() {
                    return Err(Error::Invalid("duplicate DNA1"));
                }
                dna = Some(Dna::parse(&bytes[block.start..offset], header)?);
            }
            // Blender uses separate libmap and datamap namespaces. The
            // stack address of REND can even be identical to GLOB.
            if block.code == *b"DATA" {
                if owners.is_empty() {
                    return Err(Error::Invalid("orphan DATA block"));
                }
                if block.old != 0 {
                    unique_data
                        .entry(block.old)
                        .and_modify(|i| *i = usize::MAX)
                        .or_insert(blocks.len());
                }
            } else {
                owners.push(block.start);
                if block.old != 0
                    && !matches!(&block.code, b"REND" | b"TEST" | b"DNA1" | b"ENDB")
                    && index.insert(block.old, blocks.len()).is_some()
                {
                    return Err(Error::Invalid("duplicate ID address"));
                }
            }
            blocks.push(block);
            if last {
                break;
            }
        }
        let dna = dna.ok_or(Error::Invalid("missing DNA1"))?;
        let mut scoped = HashMap::new();
        let mut owner = 0;
        for (i, b) in blocks.iter().enumerate() {
            if b.code != *b"DATA" {
                owner = b.start;
            }
            if b.code == *b"DATA"
                && unique_data.get(&b.old) == Some(&usize::MAX)
                && scoped.insert((owner, b.old), i).is_some()
            {
                return Err(Error::Invalid("duplicate DATA address within ID"));
            }
            if b.sdna != 0 {
                let st = dna
                    .structure(b.sdna)
                    .ok_or(Error::Invalid("bad SDNA index"))?;
                if st.size == 0 || b.count == 0 || st.size.checked_mul(b.count) != Some(b.len) {
                    return Err(Error::Invalid("inconsistent typed block size"));
                }
            }
        }
        Ok(Self {
            header,
            bytes,
            blocks,
            index,
            unique_data,
            scoped,
            owners,
            dna,
            evaluation: crate::scene::InstanceMode::Render,
            root_bound: None,
        })
    }

    /// Select the dependency graph for consumers evaluating this document.
    /// Authored records and the byte-preserving writer are mode independent.
    pub fn with_evaluation(mut self, mode: crate::scene::InstanceMode) -> Self {
        self.evaluation = mode;
        self
    }

    pub fn evaluation(&self) -> crate::scene::InstanceMode {
        self.evaluation
    }

    /// Canonical directory confining relative paths that traverse `..`.
    /// Linked documents inherit the root document's directory.
    pub fn root_bound(&self) -> Option<&std::path::Path> {
        self.root_bound.as_deref()
    }

    pub fn with_root_bound(mut self, root: Option<PathBuf>) -> Self {
        self.root_bound = root;
        self
    }

    pub fn header(&self) -> Header {
        self.header
    }
    pub fn dna(&self) -> &Dna {
        &self.dna
    }
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }
    fn owner(&self, from: usize) -> Option<usize> {
        let i = self.owners.partition_point(|&start| start <= from);
        self.owners.get(i.checked_sub(1)?).copied()
    }
    pub(crate) fn local_data(&self, from: usize, old: u64) -> Option<&Block> {
        let i = *self.unique_data.get(&old)?;
        let owner = self.owner(from)?;
        if i == usize::MAX {
            return self.blocks.get(*self.scoped.get(&(owner, old))?);
        }
        let b = self.blocks.get(i)?;
        (self.owner(b.start) == Some(owner)).then_some(b)
    }
    pub(crate) fn global(&self, old: u64) -> Option<&Block> {
        self.blocks.get(*self.index.get(&old)?)
    }
    pub(crate) fn resolve(&self, from: usize, old: u64) -> Option<&Block> {
        self.local_data(from, old)
            .or_else(|| self.global(old))
            .or_else(|| {
                let b = self.blocks.get(*self.unique_data.get(&old)?)?;
                // These DATA types are also published in Blender's globmap.
                matches!(
                    self.dna.structure(b.sdna)?.name.as_str(),
                    "ViewLayer" | "WorkSpaceInstanceHook" | "WorkSpaceLayout"
                )
                .then_some(b)
            })
    }
    /// Global IDs have priority. For DATA addresses reused across IDs,
    /// use Value::follow, Value::array or Value::data on the owner.
    pub fn block(&self, old: u64) -> Option<&Block> {
        self.global(old)
            .or_else(|| self.blocks.get(*self.unique_data.get(&old)?))
    }
    pub fn payload(&self, block: &Block) -> &[u8] {
        self.bytes
            .get(block.start..block.start.saturating_add(block.len))
            .unwrap_or_default()
    }
    pub fn data(&self, old: u64) -> Option<&[u8]> {
        Some(self.payload(self.block(old)?))
    }
    /// Fixed-length edits keep BHeads, relocation addresses and file offsets stable.
    /// The first mutation of a borrowed file makes a private copy.
    pub fn data_mut(&mut self, old: u64) -> Result<&mut [u8]> {
        self.data_mut_in(0, old)
    }
    /// Edit a DATA payload in the specified owning ID. Zero owner uses
    /// unscoped lookup, as in data_mut.
    pub fn data_mut_in(&mut self, owner: u64, old: u64) -> Result<&mut [u8]> {
        let b = if owner == 0 {
            self.block(old)
        } else {
            let id = self
                .global(owner)
                .ok_or(Error::Invalid("unknown DATA owner"))?;
            self.local_data(id.start, old)
        }
        .ok_or(Error::Invalid("missing block"))?;
        let range = b.start..b.start + b.len;
        Ok(&mut self.bytes.to_mut()[range])
    }
    pub fn patch_f32(&mut self, old: u64, offset: usize, values: &[f32]) -> Result<()> {
        self.patch_in(0, old, offset, values)
    }
    pub fn patch_in(&mut self, owner: u64, old: u64, offset: usize, values: &[f32]) -> Result<()> {
        let endian = self.header.endian;
        let dest = self
            .data_mut_in(owner, old)?
            .get_mut(offset..)
            .and_then(|s| s.get_mut(..values.len().checked_mul(4)?))
            .ok_or(Error::Invalid("edit outside block"))?;
        for (chunk, &v) in dest.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            chunk.copy_from_slice(&match endian {
                Endian::Little => v.to_le_bytes(),
                Endian::Big => v.to_be_bytes(),
            });
        }
        Ok(())
    }
    /// Iterate ID blocks, e.g. `ids("OB")`. Embedded IDs reside in DATA blocks.
    pub fn ids(&self, code: &str) -> impl Iterator<Item = Value<'_>> {
        let valid = (1..=4).contains(&code.len());
        let mut key = [0; 4];
        if let Some(dst) = key.get_mut(..code.len()) {
            dst.copy_from_slice(code.as_bytes())
        }
        self.blocks
            .iter()
            .filter(move |b| valid && b.code == key)
            .filter_map(|b| Value::new(self, b, 0))
    }
    pub fn get(&self, old: u64) -> Option<Value<'_>> {
        Value::new(self, self.block(old)?, 0)
    }
    pub fn array(&self, old: u64) -> impl Iterator<Item = Value<'_>> {
        self.block(old)
            .into_iter()
            .filter(|b| b.sdna != 0)
            .flat_map(move |b| (0..b.count).filter_map(move |i| Value::new(self, b, i)))
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn to_bytes(&self, mode: Compression) -> Result<Vec<u8>> {
        compression::encode(&self.bytes, mode)
    }
    pub fn write(&self, mut out: impl Write, mode: Compression) -> Result<()> {
        match mode {
            Compression::Raw => out.write_all(&self.bytes)?,
            Compression::Zstd => out.write_all(&self.to_bytes(mode)?)?,
        }
        Ok(())
    }
}

impl Blend<'static> {
    /// Stream from a file or buffered source, retaining only the decoded
    /// backing store. The byte budget here applies to raw streams too.
    pub fn from_reader(source: impl std::io::Read, limit: usize) -> Result<Self> {
        Self::index(Cow::Owned(compression::read(source, limit)?))
    }
}

#[cfg(test)]
#[test]
fn pbt_no_arbitrary_caps_compressed_blend() {
    use flate2::{Compression, write::GzEncoder};
    let header = Header::parse(b"BLENDER17-01v0503").unwrap();
    let dna = compression::decode(include_bytes!("dna.bin.gz"), usize::MAX).unwrap();
    let mut out = GzEncoder::new(Vec::new(), Compression::fast());
    out.write_all(&header.encode().unwrap()).unwrap();
    for (code, len) in [(*b"TEST", 512 << 20), (*b"DNA1", dna.len()), (*b"ENDB", 0)] {
        let block = Block {
            code,
            old: 0,
            len,
            sdna: 0,
            count: usize::from(len > 0),
            start: 0,
        };
        out.write_all(&block.encode(header).unwrap()).unwrap();
        if &code == b"DNA1" {
            out.write_all(&dna).unwrap();
        } else if len > 0 {
            use std::io::Read;
            std::io::copy(&mut std::io::repeat(0).take(len as u64), &mut out).unwrap();
        }
    }
    let bytes = out.finish().unwrap();
    assert!(Blend::parse_with_limit(&bytes, 4096).is_err());
    let file = Blend::parse(&bytes).unwrap();
    assert!(file.as_bytes().len() > 512 << 20);
    assert_eq!(file.blocks()[0].len, 512 << 20);
}
