//! Borrowed mesh buffers for streaming consumers (hashing, uploads, exporters).
//! File payloads are not necessarily aligned, even for 32-bit scalars. Return
//! byte arrays rather than casting them to potentially misaligned Rust slices.
use crate::{Blend, Endian, Error, Result, Value};

#[derive(Clone, Copy, Debug)]
pub struct Buffer<'a, const N: usize> {
    /// One item per element, or one item for a constant attribute.
    pub items: &'a [[u8; N]],
    pub len: usize,
}
impl<'a, const N: usize> Buffer<'a, N> {
    pub fn get(self, i: usize) -> Option<&'a [u8; N]> {
        if i >= self.len {
            return None;
        }
        self.items.get(if self.items.len() == 1 { 0 } else { i })
    }
    fn read(data: &'a [u8], len: usize, single: bool) -> Result<Self> {
        let count = if single && len > 0 { 1 } else { len };
        let items = data
            .as_chunks::<N>()
            .0
            .get(..count)
            .ok_or(Error::Invalid("short mesh buffer"))?;
        Ok(Self { items, len })
    }
}

/// Raw position and topology views. Attribute components use file byte order.
#[derive(Clone, Copy, Debug)]
pub struct MeshBuffers<'a> {
    pub name: &'a str,
    pub old: u64,
    pub endian: Endian,
    pub positions: Buffer<'a, 12>,
    pub edges: Buffer<'a, 8>,
    pub corner_verts: Buffer<'a, 4>,
    pub corner_edges: Buffer<'a, 4>,
    pub face_offsets: Buffer<'a, 4>,
    pub uvs: Option<Buffer<'a, 8>>,
    pub material_indices: Option<Buffer<'a, 4>>,
    pub sharp_faces: Option<Buffer<'a, 1>>,
}

impl Blend<'_> {
    /// Borrow essential mesh arrays and the first corner float2 layer, without
    /// copying the geometry. Use `meshes()` for all layers and owned values.
    pub fn mesh_buffers(&self) -> impl Iterator<Item = Result<MeshBuffers<'_>>> {
        self.ids("ME").map(MeshBuffers::read)
    }
}

impl<'a> MeshBuffers<'a> {
    fn read(mesh: Value<'a>) -> Result<Self> {
        let size = |name| {
            usize::try_from(mesh.int(name)).map_err(|_| Error::Invalid("negative mesh count"))
        };
        let (nv, ne, nf, nc) = (
            size("totvert")?,
            size("totedge")?,
            size("totpoly")?,
            size("totloop")?,
        );
        let (mut positions, mut edges, mut verts, mut corners, mut uvs, mut indices, mut sharp) =
            (None, None, None, None, None, None, None);
        let mut layer = |attr: Value<'a>, domain: i64, uv: bool| -> Result<()> {
            let name = attr.string("name");
            let array = if attr.ty() == "Attribute" {
                attr.follow("data").filter(|a| a.ty() == "AttributeArray")
            } else {
                Some(attr)
            };
            let Some(array) = array else { return Ok(()) };
            let bytes = array.data("data").unwrap_or_default();
            let single = array.int("is_single") != 0;
            match (domain, name) {
                (0, "position") => positions = Some(Buffer::read(bytes, nv, single)?),
                (1, ".edge_verts") => edges = Some(Buffer::read(bytes, ne, single)?),
                (3, ".corner_vert") => verts = Some(Buffer::read(bytes, nc, single)?),
                (3, ".corner_edge") => corners = Some(Buffer::read(bytes, nc, single)?),
                (3, _) if uv && uvs.is_none() => uvs = Some(Buffer::read(bytes, nc, single)?),
                (2, "material_index") => indices = Some(Buffer::read(bytes, nf, single)?),
                (2, "sharp_face") => sharp = Some(Buffer::read(bytes, nf, single)?),
                _ => {}
            }
            Ok(())
        };
        for attr in mesh.array("attribute_storage.dna_attributes") {
            layer(attr, attr.int("domain"), attr.int("data_type") == 6)?;
        }
        for (domain, path) in [
            "vdata.layers",
            "edata.layers",
            "pdata.layers",
            "ldata.layers",
        ]
        .into_iter()
        .enumerate()
        {
            for attr in mesh.array(path) {
                layer(attr, domain as i64, attr.int("type") == 49)?;
            }
        }
        let offsets = mesh.data("poly_offset_indices").unwrap_or_default();
        Ok(Self {
            name: mesh.id_name(),
            old: mesh.old(),
            endian: mesh.header().endian,
            positions: required(positions, nv)?,
            edges: required(edges, ne)?,
            corner_verts: required(verts, nc)?,
            corner_edges: required(corners, nc)?,
            face_offsets: Buffer::read(
                offsets,
                if nf == 0 {
                    0
                } else {
                    nf.checked_add(1).ok_or(Error::Invalid("face count"))?
                },
                false,
            )?,
            uvs,
            material_indices: indices,
            sharp_faces: sharp,
        })
    }
}

fn required<const N: usize>(buffer: Option<Buffer<'_, N>>, count: usize) -> Result<Buffer<'_, N>> {
    if count == 0 {
        return Ok(Buffer { items: &[], len: 0 });
    }
    buffer.ok_or(Error::Invalid("missing mesh buffer"))
}
