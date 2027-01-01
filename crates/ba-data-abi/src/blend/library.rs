//! Typed Library, Image, VFont and Sound views, packed-file slices and
//! external/linked-ID discovery.

use super::Blend;
use super::linked::{LinkedGraph, linked_read_graph};
use crate::wire::{R, W};
use std::path::Path;

const OP_LIBRARIES: u32 = 0x0287;
const OP_IMAGES: u32 = 0x0288;
const OP_VFONTS: u32 = 0x0289;
const OP_SOUNDS: u32 = 0x028A;
const OP_PACKED_BYTES: u32 = 0x028B;
const OP_LINKED_IDS: u32 = 0x028C;
const OP_LINKED_IDS_FROM: u32 = 0x028D;
const OP_EXTERNAL_FILES: u32 = 0x028E;
const OP_RESOLVE_FILE_LIBS: u32 = 0x028F;

type WireReader<T> = for<'a, 'b> fn(&'a mut R<'b>) -> std::result::Result<T, String>;

fn decode_vec<T>(out: &[u8], read: WireReader<T>) -> Vec<T> {
    let mut r = R::new(out);
    let n = match r.usize() {
        Ok(n) => n,
        Err(_) => return Vec::new(),
    };
    let mut items = Vec::with_capacity(n);
    for _ in 0..n {
        match read(&mut r) {
            Ok(v) => items.push(v),
            Err(_) => break,
        }
    }
    items
}

/// A PackedFile header. The payload is referenced by address and read on
/// demand with [`PackedFile::bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedFile {
    owner_start: usize,
    /// Address of the PackedFile struct block.
    pub old: u64,
    /// Declared payload size in bytes.
    pub size: usize,
    /// Persisted read cursor (normally zero).
    pub seek: i32,
    /// Address of the raw payload block pointed to by `PackedFile.data`.
    pub data: u64,
}

impl PackedFile {
    /// Borrow the packed payload bytes without copying. Returns `None` when
    /// the payload block is missing or shorter than the declared size.
    pub fn bytes<'a>(&self, blend: &'a Blend<'_>) -> Option<&'a [u8]> {
        let owner_start = u64::try_from(self.owner_start).ok()?;
        let size = u64::try_from(self.size).ok()?;
        let mut w = W::new();
        w.u64(blend.handle());
        w.u64(owner_start);
        w.u64(self.old);
        w.u64(size);
        w.i32(self.seek);
        w.u64(self.data);
        let (rc, out) = blend.call(OP_PACKED_BYTES, &w.buf);
        if rc != 0 {
            return None;
        }
        let mut r = R::new(&out);
        let found = r.bool().ok()?;
        if !found {
            return None;
        }
        let ptr = r.u64().ok()?;
        let len = r.usize().ok()?;
        if len == 0 {
            return Some(&[]);
        }
        if ptr == 0 {
            return None;
        }
        // SAFETY: the pure-Blood payload returns a pinned slice into the live
        // blend backing (Rust slice or handle-owned base/overlay).
        Some(unsafe { std::slice::from_raw_parts(ptr as *const u8, len) })
    }

    /// Whether the packed payload has zero declared length.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
}

/// One entry in an image's packed-file list (UDIM tiles or multiview views).
#[derive(Debug, Clone)]
pub struct ImagePackedFile {
    /// Address of the ImagePackedFile block.
    pub old: u64,
    /// Original filepath stored alongside this packed payload.
    pub path: String,
    /// Multiview index.
    pub view: i32,
    /// UDIM tile number (1001 for a non-UDIM image).
    pub tile_number: i32,
    /// The packed payload header, if present.
    pub packed: Option<PackedFile>,
}

impl ImagePackedFile {
    /// Alias for [`Self::path`] matching Blender's field name.
    pub fn filepath(&self) -> &str {
        &self.path
    }

    /// Borrow this packed file's bytes.
    pub fn bytes<'a>(&self, blend: &'a Blend<'_>) -> Option<&'a [u8]> {
        self.packed.as_ref().and_then(|p| p.bytes(blend))
    }
}

/// Typed view of an `Image` (IM) datablock.
#[derive(Debug, Clone)]
pub struct Image {
    /// Address of the Image block.
    pub old: u64,
    /// ID name with the `IM` prefix removed.
    pub name: String,
    /// External filepath (empty for generated/viewer/render-result images).
    pub path: String,
    /// Raw Blender `eImageSource` value.
    pub source: i16,
    /// `eImageType` value (0 = image, 1 = multilayer, ...).
    pub image_type: i16,
    /// Raw `eImage_Flag` bitfield.
    pub flag: i32,
    /// Convenience single packed payload: the legacy pointer, or the first
    /// entry of `packed_files`.
    pub packed: Option<PackedFile>,
    /// New-style packed-file list.
    pub packed_files: Vec<ImagePackedFile>,
}

impl Image {
    /// Alias for [`Self::path`] matching Blender's field name.
    pub fn filepath(&self) -> &str {
        &self.path
    }

    /// Borrow the convenience packed payload's bytes.
    pub fn packed_bytes<'a>(&self, blend: &'a Blend<'_>) -> Option<&'a [u8]> {
        self.packed.as_ref().and_then(|p| p.bytes(blend))
    }
}

/// Typed view of a `VFont` (VF) datablock.
#[derive(Debug, Clone)]
pub struct VFont {
    /// Address of the VFont block.
    pub old: u64,
    /// ID name with the `VF` prefix removed.
    pub name: String,
    /// Font filepath (for the built-in font this is `<builtin>`).
    pub path: String,
    /// Packed font payload, if the font is packed.
    pub packed: Option<PackedFile>,
}

impl VFont {
    /// Alias for [`Self::path`] matching Blender's field name.
    pub fn filepath(&self) -> &str {
        &self.path
    }

    /// Borrow the packed font bytes.
    pub fn packed_bytes<'a>(&self, blend: &'a Blend<'_>) -> Option<&'a [u8]> {
        self.packed.as_ref().and_then(|p| p.bytes(blend))
    }
}

/// Typed view of a `bSound` (SO) datablock.
#[derive(Debug, Clone)]
pub struct Sound {
    /// Address of the bSound block.
    pub old: u64,
    /// ID name with the `SO` prefix removed.
    pub name: String,
    /// Sound filepath.
    pub path: String,
    /// Packed sound payload (legacy `packedfile` or `newpackedfile`).
    pub packed: Option<PackedFile>,
    /// Playback volume.
    pub volume: f32,
    /// Playback pitch.
    pub pitch: f32,
    /// Spatial attenuation.
    pub attenuation: f32,
    /// Minimum gain.
    pub min_gain: f32,
    /// Maximum gain.
    pub max_gain: f32,
    /// Spatial distance.
    pub distance: f32,
    /// Sample rate in Hz.
    pub samplerate: i32,
    /// Channel count.
    pub channels: i32,
    /// Raw `eSound_Flag` value.
    pub flags: u16,
    /// Stream index for multi-stream audio.
    pub stream_index: i16,
}

impl Sound {
    /// Alias for [`Self::path`] matching Blender's field name.
    pub fn filepath(&self) -> &str {
        &self.path
    }

    /// Borrow the packed sound bytes.
    pub fn packed_bytes<'a>(&self, blend: &'a Blend<'_>) -> Option<&'a [u8]> {
        self.packed.as_ref().and_then(|p| p.bytes(blend))
    }
}

/// Typed view of a `Library` (LI) datablock.
#[derive(Debug, Clone)]
pub struct Library {
    /// Address of the Library block.
    pub old: u64,
    /// ID name with the `LI` prefix removed.
    pub name: String,
    /// Path of the linked blend file (may be relative or edited).
    pub path: String,
    /// Raw `LibraryFlag` bitfield.
    pub flag: u16,
    /// Address of the parent library for archive libraries, or zero.
    pub archive_parent: u64,
    /// Packed blend-file payload, or `None` if not packed.
    pub packed: Option<PackedFile>,
}

impl Library {
    /// Alias for [`Self::path`] matching Blender's field name.
    pub fn filepath(&self) -> &str {
        &self.path
    }

    /// Borrow the packed library blend bytes.
    pub fn packed_bytes<'a>(&self, blend: &'a Blend<'_>) -> Option<&'a [u8]> {
        self.packed.as_ref().and_then(|p| p.bytes(blend))
    }

    /// Iterate IDs whose `id.lib` pointer refers to this library.
    pub fn linked_ids<'a>(&self, blend: &'a Blend<'_>) -> impl Iterator<Item = LinkedId> + 'a {
        blend.linked_ids_from(self.old)
    }
}

/// Kind of an external file reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExternalKind {
    /// `LI` library blend file.
    Library,
    /// `IM` image file.
    Image,
    /// `VF` font file.
    VFont,
    /// `SO` sound file.
    Sound,
}

impl ExternalKind {
    /// Two-letter Blender ID code for this reference kind.
    pub const fn code(self) -> &'static str {
        match self {
            Self::Library => "LI",
            Self::Image => "IM",
            Self::VFont => "VF",
            Self::Sound => "SO",
        }
    }
}

/// A path-bearing datablock, for resolving external files in a blend.
#[derive(Debug, Clone)]
pub struct ExternalFile {
    /// Address of the owning ID block.
    pub old: u64,
    /// ID name with its two-letter prefix removed.
    pub name: String,
    /// Which kind of datablock owns the path.
    pub kind: ExternalKind,
    /// The external filepath.
    pub path: String,
    /// Packed payload for this file, if any.
    pub packed: Option<PackedFile>,
}

/// Alias used in prose for an [`ExternalFile`].
pub type ExternalReference = ExternalFile;

impl ExternalFile {
    /// Two-letter ID code of the owning datablock.
    pub const fn code(&self) -> &'static str {
        self.kind.code()
    }

    /// Alias for [`Self::path`] matching Blender's field name.
    pub fn filepath(&self) -> &str {
        &self.path
    }

    /// Borrow the packed payload bytes, if this external file is packed.
    pub fn packed_bytes<'a>(&self, blend: &'a Blend<'_>) -> Option<&'a [u8]> {
        self.packed.as_ref().and_then(|p| p.bytes(blend))
    }

    /// Whether this reference carries packed data.
    pub fn is_packed(&self) -> bool {
        self.packed.is_some()
    }
}

/// An ID datablock linked from a [`Library`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedId {
    /// Address of the linked ID block.
    pub old: u64,
    /// ID name with its two-letter prefix removed.
    pub name: String,
    /// Two-letter ID code (`OB`, `ME`, `IM`, ...).
    pub code: String,
    /// Address of the owning Library block (`id.lib`).
    pub library: u64,
}

impl LinkedId {
    /// Resolve the owning library datablock.
    pub fn resolve_library(&self, blend: &Blend<'_>) -> Option<Library> {
        blend.libraries().find(|lib| lib.old == self.library)
    }
}

fn read_packed(r: &mut R<'_>) -> std::result::Result<PackedFile, String> {
    Ok(PackedFile {
        owner_start: r.usize()?,
        old: r.u64()?,
        size: r.usize()?,
        seek: r.i32()?,
        data: r.u64()?,
    })
}

fn read_opt_packed(r: &mut R<'_>) -> std::result::Result<Option<PackedFile>, String> {
    if r.bool()? {
        Ok(Some(read_packed(r)?))
    } else {
        Ok(None)
    }
}

fn read_image_packed(r: &mut R<'_>) -> std::result::Result<ImagePackedFile, String> {
    Ok(ImagePackedFile {
        old: r.u64()?,
        path: r.str()?,
        view: r.i32()?,
        tile_number: r.i32()?,
        packed: read_opt_packed(r)?,
    })
}

fn read_image(r: &mut R<'_>) -> std::result::Result<Image, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let path = r.str()?;
    let source = r.i16()?;
    let image_type = r.i16()?;
    let flag = r.i32()?;
    let packed = read_opt_packed(r)?;
    let n = r.usize()?;
    let mut packed_files = Vec::with_capacity(n);
    for _ in 0..n {
        packed_files.push(read_image_packed(r)?);
    }
    Ok(Image {
        old,
        name,
        path,
        source,
        image_type,
        flag,
        packed,
        packed_files,
    })
}

fn read_vfont(r: &mut R<'_>) -> std::result::Result<VFont, String> {
    Ok(VFont {
        old: r.u64()?,
        name: r.str()?,
        path: r.str()?,
        packed: read_opt_packed(r)?,
    })
}

fn read_sound(r: &mut R<'_>) -> std::result::Result<Sound, String> {
    Ok(Sound {
        old: r.u64()?,
        name: r.str()?,
        path: r.str()?,
        packed: read_opt_packed(r)?,
        volume: r.f32()?,
        pitch: r.f32()?,
        attenuation: r.f32()?,
        min_gain: r.f32()?,
        max_gain: r.f32()?,
        distance: r.f32()?,
        samplerate: r.i32()?,
        channels: r.i32()?,
        flags: r.u16()?,
        stream_index: r.i16()?,
    })
}

fn read_library(r: &mut R<'_>) -> std::result::Result<Library, String> {
    Ok(Library {
        old: r.u64()?,
        name: r.str()?,
        path: r.str()?,
        flag: r.u16()?,
        archive_parent: r.u64()?,
        packed: read_opt_packed(r)?,
    })
}

fn read_external_file(r: &mut R<'_>) -> std::result::Result<ExternalFile, String> {
    let old = r.u64()?;
    let name = r.str()?;
    let kind = match r.u8()? {
        0 => ExternalKind::Library,
        1 => ExternalKind::Image,
        2 => ExternalKind::VFont,
        3 => ExternalKind::Sound,
        v => return Err(format!("invalid external kind tag {v}")),
    };
    let path = r.str()?;
    let packed = read_opt_packed(r)?;
    Ok(ExternalFile {
        old,
        name,
        kind,
        path,
        packed,
    })
}

fn read_linked_id(r: &mut R<'_>) -> std::result::Result<LinkedId, String> {
    Ok(LinkedId {
        old: r.u64()?,
        name: r.str()?,
        code: r.str()?,
        library: r.u64()?,
    })
}

impl Blend<'_> {
    /// Iterate `Library` (LI) datablocks.
    pub fn libraries(&self) -> impl Iterator<Item = Library> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        match self.call(OP_LIBRARIES, &w.buf) {
            (0, out) => decode_vec(&out, read_library).into_iter(),
            _ => Vec::new().into_iter(),
        }
    }

    /// Iterate `Image` (IM) datablocks.
    pub fn images(&self) -> impl Iterator<Item = Image> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        match self.call(OP_IMAGES, &w.buf) {
            (0, out) => decode_vec(&out, read_image).into_iter(),
            _ => Vec::new().into_iter(),
        }
    }

    /// Iterate `VFont` (VF) datablocks.
    pub fn vfonts(&self) -> impl Iterator<Item = VFont> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        match self.call(OP_VFONTS, &w.buf) {
            (0, out) => decode_vec(&out, read_vfont).into_iter(),
            _ => Vec::new().into_iter(),
        }
    }

    /// Alias for [`Blend::vfonts`].
    pub fn fonts(&self) -> impl Iterator<Item = VFont> + '_ {
        self.vfonts()
    }

    /// Iterate `bSound` (SO) datablocks.
    pub fn sounds(&self) -> impl Iterator<Item = Sound> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        match self.call(OP_SOUNDS, &w.buf) {
            (0, out) => decode_vec(&out, read_sound).into_iter(),
            _ => Vec::new().into_iter(),
        }
    }

    /// Lazily borrow a packed file's payload bytes.
    pub fn packed_bytes<'a>(&'a self, packed: &PackedFile) -> Option<&'a [u8]> {
        packed.bytes(self)
    }

    /// Iterate every ID that carries a non-zero `id.lib` linked-library
    /// pointer, in block order.
    pub fn linked_ids(&self) -> impl Iterator<Item = LinkedId> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        match self.call(OP_LINKED_IDS, &w.buf) {
            (0, out) => decode_vec(&out, read_linked_id).into_iter(),
            _ => Vec::new().into_iter(),
        }
    }

    /// Iterate linked IDs belonging to one Library block address.
    pub fn linked_ids_from(&self, library: u64) -> impl Iterator<Item = LinkedId> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        w.u64(library);
        match self.call(OP_LINKED_IDS_FROM, &w.buf) {
            (0, out) => decode_vec(&out, read_linked_id).into_iter(),
            _ => Vec::new().into_iter(),
        }
    }

    /// Iterate external path references from Library, Image, VFont and Sound
    /// datablocks.
    pub fn external_files(&self) -> impl Iterator<Item = ExternalFile> + '_ {
        let mut w = W::new();
        w.u64(self.handle());
        match self.call(OP_EXTERNAL_FILES, &w.buf) {
            (0, out) => decode_vec(&out, read_external_file).into_iter(),
            _ => Vec::new().into_iter(),
        }
    }
}

/// Resolve document-relative libraries once and retain the exact decoded
/// data blocks for Rig::read_linked.
/// Pass the document path when available. A directory alone denotes an
/// unnamed, in-memory root; no sibling filename is reserved in that case.
pub fn resolve_file_libraries<'a>(
    file: &'a Blend<'_>,
    location: &Path,
) -> Option<(LinkedGraph, Vec<Blend<'a>>)> {
    let mut w = W::new();
    w.u64(file.handle());
    if w.try_path(location).is_err() {
        return None;
    }
    let (rc, out) = file.call(OP_RESOLVE_FILE_LIBS, &w.buf);
    if rc != 0 {
        return None;
    }
    let mut r = R::new(&out);
    if !r.bool().ok()? {
        return None;
    }
    let count = r.usize().ok()?;
    let mut files: Vec<Blend<'a>> = Vec::with_capacity(count);
    for _ in 0..count {
        let blend = Blend::from_blood_meta(&mut r).ok()?;
        files.push(blend);
    }
    let graph = linked_read_graph(&mut r).ok()?;
    Some((graph, files))
}
