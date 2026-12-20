//! Typed Library, Image, VFont and Sound views, packed-file slices and
//! external/linked-ID discovery.
//!
//! Blender stores an ID's external path in its `filepath` DNA field. Some
//! SDNA builds (including the 5.3 seed format) name that field `name`; the
//! parser accepts either spelling. Packed data is never copied while
//! iterating: [`PackedFile`] records the payload pointer and length, and
//! [`PackedFile::bytes`] lazily slices the blend buffer.

use crate::linked::{LibraryProvider, LibraryRequest, LinkedGraph, ProviderResult, ResolveOptions};
use crate::{Blend, Value};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

/// Cap on linked-list traversal so a malformed cyclic or absurd list cannot
/// allocate without bound. Real UDIM packed lists stay far below this.
const MAX_LIST_ITEMS: usize = 4096;

fn path_of(v: Value<'_>) -> String {
    let field = if v.field("filepath").is_some() {
        "filepath"
    } else {
        "name"
    };
    v.string(field).to_owned()
}

fn as_i16(v: Value<'_>, name: &str) -> i16 {
    i16::try_from(v.int(name)).unwrap_or(0)
}

fn as_i32(v: Value<'_>, name: &str) -> i32 {
    i32::try_from(v.int(name)).unwrap_or(0)
}

fn as_u16(v: Value<'_>, name: &str) -> u16 {
    u16::try_from(v.int(name)).unwrap_or(0)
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
        if self.size == 0 {
            return Some(&[]);
        }
        blend
            .payload(blend.local_data(self.owner_start, self.data)?)
            .get(..self.size)
    }

    /// Whether the packed payload has zero declared length.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
}

fn packed_at(owner: Value<'_>, old: u64) -> Option<PackedFile> {
    if old == 0 {
        return None;
    }
    let v = owner.get(old)?;
    if v.ty() != "PackedFile" {
        return None;
    }
    Some(PackedFile {
        owner_start: owner.block_start(),
        old: v.old(),
        size: usize::try_from(v.int("size")).ok()?,
        seek: as_i32(v, "seek"),
        data: v.ptr("data"),
    })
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
        let v = blend.get(self.library)?;
        Library::from_value(v)
    }
}

impl Library {
    fn from_value(v: Value<'_>) -> Option<Self> {
        if v.ty() != "Library" {
            return None;
        }
        Some(Self {
            old: v.old(),
            name: v.id_name().to_owned(),
            path: path_of(v),
            flag: as_u16(v, "flag"),
            archive_parent: v.ptr("archive_parent_library"),
            packed: packed_at(v, v.ptr("packedfile")),
        })
    }
}

impl Image {
    fn from_value(v: Value<'_>) -> Option<Self> {
        if v.ty() != "Image" {
            return None;
        }
        let packed_files: Vec<ImagePackedFile> = v
            .list("packedfiles")
            .take(MAX_LIST_ITEMS)
            .filter(|item| item.ty() == "ImagePackedFile")
            .map(|item| ImagePackedFile {
                old: item.old(),
                path: path_of(item),
                view: as_i32(item, "view"),
                tile_number: as_i32(item, "tile_number"),
                packed: packed_at(item, item.ptr("packedfile")),
            })
            .collect();
        let direct = packed_at(v, v.ptr("packedfile"));
        let packed = direct.or_else(|| packed_files.iter().find_map(|f| f.packed.clone()));
        Some(Self {
            old: v.old(),
            name: v.id_name().to_owned(),
            path: path_of(v),
            source: as_i16(v, "source"),
            image_type: as_i16(v, "type"),
            flag: as_i32(v, "flag"),
            packed,
            packed_files,
        })
    }
}

impl VFont {
    fn from_value(v: Value<'_>) -> Option<Self> {
        if v.ty() != "VFont" {
            return None;
        }
        Some(Self {
            old: v.old(),
            name: v.id_name().to_owned(),
            path: path_of(v),
            packed: packed_at(v, v.ptr("packedfile")),
        })
    }
}

impl Sound {
    fn from_value(v: Value<'_>) -> Option<Self> {
        if v.ty() != "bSound" {
            return None;
        }
        let packed =
            packed_at(v, v.ptr("packedfile")).or_else(|| packed_at(v, v.ptr("newpackedfile")));
        Some(Self {
            old: v.old(),
            name: v.id_name().to_owned(),
            path: path_of(v),
            packed,
            volume: v.float("volume"),
            pitch: v.float("pitch"),
            attenuation: v.float("attenuation"),
            min_gain: v.float("min_gain"),
            max_gain: v.float("max_gain"),
            distance: v.float("distance"),
            samplerate: as_i32(v, "samplerate"),
            channels: as_i32(v, "audio_channels"),
            flags: as_u16(v, "flags"),
            stream_index: as_i16(v, "stream_index"),
        })
    }
}

impl Blend<'_> {
    /// Iterate `Library` (LI) datablocks.
    pub fn libraries(&self) -> impl Iterator<Item = Library> + '_ {
        self.ids("LI").filter_map(Library::from_value)
    }

    /// Iterate `Image` (IM) datablocks.
    pub fn images(&self) -> impl Iterator<Item = Image> + '_ {
        self.ids("IM").filter_map(Image::from_value)
    }

    /// Iterate `VFont` (VF) datablocks.
    pub fn vfonts(&self) -> impl Iterator<Item = VFont> + '_ {
        self.ids("VF").filter_map(VFont::from_value)
    }

    /// Alias for [`Blend::vfonts`].
    pub fn fonts(&self) -> impl Iterator<Item = VFont> + '_ {
        self.vfonts()
    }

    /// Iterate `bSound` (SO) datablocks.
    pub fn sounds(&self) -> impl Iterator<Item = Sound> + '_ {
        self.ids("SO").filter_map(Sound::from_value)
    }

    /// Lazily borrow a packed file's payload bytes.
    pub fn packed_bytes<'a>(&'a self, packed: &PackedFile) -> Option<&'a [u8]> {
        packed.bytes(self)
    }

    /// Iterate every ID that carries a non-zero `id.lib` linked-library
    /// pointer, in block order.
    pub fn linked_ids(&self) -> impl Iterator<Item = LinkedId> + '_ {
        // LI is followed by ID placeholders, not full Object / Collection
        // structs. Their actual kind is in the first two bytes of ID.name.
        self.blocks()
            .iter()
            .filter(|b| b.code != *b"DATA")
            .filter_map(|b| {
                let v = Value::new(self, b, 0)?;
                let id = if v.ty() == "ID" { v } else { v.field("id")? };
                let library = id.ptr("lib");
                if library == 0 {
                    return None;
                }
                Some(LinkedId {
                    old: b.old,
                    name: id.id_name().to_owned(),
                    code: id.string("name").get(..2)?.to_owned(),
                    library,
                })
            })
    }

    /// Iterate linked IDs belonging to one Library block address.
    pub fn linked_ids_from(&self, library: u64) -> impl Iterator<Item = LinkedId> + '_ {
        self.linked_ids().filter(move |id| id.library == library)
    }

    /// Iterate external path references from Library, Image, VFont and Sound
    /// datablocks. References with an empty path are skipped; packed data is
    /// exposed lazily through [`ExternalFile::packed_bytes`].
    pub fn external_files(&self) -> impl Iterator<Item = ExternalFile> + '_ {
        let libraries = self
            .libraries()
            .filter(|item| !item.path.is_empty())
            .map(|item| ExternalFile {
                old: item.old,
                name: item.name,
                kind: ExternalKind::Library,
                path: item.path,
                packed: item.packed,
            });
        let images = self
            .images()
            .filter(|item| !item.path.is_empty())
            .map(|item| ExternalFile {
                old: item.old,
                name: item.name,
                kind: ExternalKind::Image,
                path: item.path,
                packed: item.packed,
            });
        let fonts = self
            .vfonts()
            .filter(|item| !item.path.is_empty())
            .map(|item| ExternalFile {
                old: item.old,
                name: item.name,
                kind: ExternalKind::VFont,
                path: item.path,
                packed: item.packed,
            });
        let sounds = self
            .sounds()
            .filter(|item| !item.path.is_empty())
            .map(|item| ExternalFile {
                old: item.old,
                name: item.name,
                kind: ExternalKind::Sound,
                path: item.path,
                packed: item.packed,
            });
        libraries.chain(images).chain(fonts).chain(sounds)
    }
}

/// Confined, per-import reader. Keep aliases of one canonical file from
/// racing a second disk read, without caching stale data across imports.
pub(crate) struct FileLibraryProvider {
    root: PathBuf,
    remaining: usize,
    pub(crate) cache: HashMap<PathBuf, Arc<[u8]>>,
}

impl FileLibraryProvider {
    pub(crate) fn new(dir: &Path, limit: usize) -> Option<Self> {
        Some(Self {
            root: dir.canonicalize().ok()?,
            remaining: limit,
            cache: HashMap::new(),
        })
    }
}

impl LibraryProvider for FileLibraryProvider {
    fn load(&mut self, request: &LibraryRequest<'_>) -> ProviderResult {
        let resolved = Path::new(&request.resolved_path);
        if !request.raw_path.starts_with("//")
            || !request.raw_path.ends_with(".blend")
            || !resolved
                .components()
                .all(|p| matches!(p, Component::Normal(_)))
        {
            return Ok(None);
        }
        let Ok(path) = self.root.join(resolved).canonicalize() else {
            return Ok(None);
        };
        if !path.starts_with(&self.root) || !path.is_file() {
            return Ok(None);
        }
        if let Some(bytes) = self.cache.get(&path) {
            return Ok(Some(bytes.to_vec()));
        }
        if self.remaining == 0 {
            return Ok(None);
        }
        let Ok(file) = File::open(&path) else {
            return Ok(None);
        };
        let mut data = Vec::new();
        if file
            .take(self.remaining as u64 + 1)
            .read_to_end(&mut data)
            .is_err()
            || data.len() > self.remaining
        {
            return Ok(None);
        }
        self.remaining -= data.len();
        self.cache.insert(path, Arc::from(data.as_slice()));
        Ok(Some(data))
    }
}

/// Resolve document-relative libraries once and retain the exact decoded
/// data blocks for Rig::read_linked. Raw and expanded bytes are both bounded.
/// Pass the document path when available. A directory alone denotes an
/// unnamed, in-memory root; no sibling filename is reserved in that case.
pub fn resolve_file_libraries<'a>(
    file: &'a Blend<'_>,
    location: &Path,
) -> Option<(LinkedGraph, Vec<Blend<'a>>)> {
    const LIMIT: usize = 128 << 20;
    let (dir, root_path) = if location.is_dir() {
        (location, None)
    } else {
        let dir = location
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        (dir, Some(location.file_name()?.to_str()?.to_owned()))
    };
    let mut provider = FileLibraryProvider::new(dir, LIMIT)?;
    let options = ResolveOptions {
        root_path,
        max_depth: 4,
        max_files: 8,
    };
    let mut views = crate::linked::FileViews {
        remaining: LIMIT,
        children: Vec::new(),
    };
    let graph = LinkedGraph::resolve_inner(file, options, &mut provider, Some(&mut views)).ok()?;
    if graph.files.len() == 1 {
        return None;
    }
    drop(provider);
    let mut files = Vec::with_capacity(graph.files.len());
    files.push(
        Blend::parse(file.as_bytes())
            .ok()?
            .with_evaluation(file.evaluation()),
    );
    for child in views.children {
        files.push(child?.with_evaluation(file.evaluation()));
    }
    Some((graph, files))
}
