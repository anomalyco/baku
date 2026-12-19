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
    fn read(data: &'a [u8], len: usize, expected: Option<usize>, single: bool) -> Result<Self> {
        if !single && expected.is_some_and(|n| n != len) {
            return Err(Error::Invalid("attribute size mismatch"));
        }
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
        let size = |new_name, old_name| {
            let v = mesh.field(new_name).or_else(|| mesh.field(old_name));
            usize::try_from(v.map_or(0, |f| f.int("")))
                .map_err(|_| Error::Invalid("negative mesh count"))
        };
        let (nv, ne, nf, nc) = (
            size("verts_num", "totvert")?,
            size("edges_num", "totedge")?,
            size("faces_num", "totpoly")?,
            size("corners_num", "totloop")?,
        );
        let (mut positions, mut edges, mut verts, mut corners, mut uvs, mut indices, mut sharp) =
            (None, None, None, None, None, None, None);
        let mut assign = |domain: i64,
                          kind: i64,
                          name: &str,
                          bytes: &'a [u8],
                          expected: Option<usize>,
                          single: bool|
         -> Result<()> {
            match (domain, kind, name) {
                (0, 7, "position") if positions.is_none() => {
                    positions = Some(Buffer::read(bytes, nv, expected, single)?);
                }
                (1, 4, ".edge_verts") if edges.is_none() => {
                    edges = Some(Buffer::read(bytes, ne, expected, single)?);
                }
                (3, 3, ".corner_vert") if verts.is_none() => {
                    verts = Some(Buffer::read(bytes, nc, expected, single)?);
                }
                (3, 3, ".corner_edge") if corners.is_none() => {
                    corners = Some(Buffer::read(bytes, nc, expected, single)?);
                }
                (3, 6, _) if !name.is_empty() && uvs.is_none() => {
                    uvs = Some(Buffer::read(bytes, nc, expected, single)?);
                }
                (2, 3, "material_index") if indices.is_none() => {
                    indices = Some(Buffer::read(bytes, nf, expected, single)?);
                }
                (2, 0, "sharp_face") if sharp.is_none() => {
                    sharp = Some(Buffer::read(bytes, nf, expected, single)?);
                }
                _ => {}
            }
            Ok(())
        };
        let attr_count =
            usize::try_from(mesh.int("attribute_storage.dna_attributes_num")).unwrap_or(0);
        for attr in mesh
            .array("attribute_storage.dna_attributes")
            .take(attr_count)
        {
            let name = attr.string("name");
            let (bytes, expected, single) = match attr.int("storage_type") {
                0 => {
                    let Some(array) = attr.follow("data").filter(|a| a.ty() == "AttributeArray")
                    else {
                        continue;
                    };
                    let count = array.int("size");
                    if count < 0 {
                        return Err(Error::Invalid("negative attribute size"));
                    }
                    let count = usize::try_from(count)
                        .map_err(|_| Error::Invalid("attribute too large"))?;
                    (
                        array.data("data").unwrap_or_default(),
                        Some(count),
                        array.int("is_single") != 0 && count > 0,
                    )
                }
                1 => {
                    let Some(single) = attr.follow("data").filter(|a| a.ty() == "AttributeSingle")
                    else {
                        continue;
                    };
                    (single.data("data").unwrap_or_default(), None, true)
                }
                _ => continue,
            };
            assign(
                attr.int("domain"),
                attr.int("data_type"),
                name,
                bytes,
                expected,
                single,
            )?;
        }
        for (domain, (new_name, old_name)) in [
            ("vert_data", "vdata"),
            ("edge_data", "edata"),
            ("face_data", "pdata"),
            ("corner_data", "ldata"),
        ]
        .into_iter()
        .enumerate()
        {
            let Some(custom) = mesh.field(new_name).or_else(|| mesh.field(old_name)) else {
                continue;
            };
            let layer_count = usize::try_from(custom.int("totlayer")).unwrap_or(0);
            for layer in custom.array("layers").take(layer_count) {
                let kind = match layer.int("type") {
                    48 => 7,
                    46 => 4,
                    11 => 3,
                    49 => 6,
                    50 => 0,
                    _ => continue,
                };
                let bytes = layer.data("data").unwrap_or_default();
                assign(
                    domain as i64,
                    kind,
                    layer.string("name"),
                    bytes,
                    None,
                    false,
                )?;
            }
        }
        let offsets = mesh
            .data("poly_offset_indices")
            .or_else(|| mesh.data("face_offset_indices"))
            .unwrap_or_default();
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
                None,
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
