//! glTF/GLB reading: the container, its resources and its accessors.
//!
//! The document stays JSON and everything else is read on demand. Buffers and views are bounded
//! by `MAX_RESOURCE`, accessors by `MAX_FLOATS` and Draco streams by their own decode limits, and
//! every offset and length is checked against its buffer before a byte is read, so a malformed
//! file fails with an error instead of a panic.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use draco_gltf::{
    ComponentType as DracoType, DecodeLimits, DracoPrimitiveContract, DracoPrimitiveExtension,
    JsonValue, PackedAttribute, PackedGeometry, PrimitiveMode,
};
use meshoptimizer as meshopt;
use serde_json::Value;

use super::Result;

/// The GLB chunk types, `JSON` and `BIN`.
const GLB_JSON: u32 = 0x4E4F_534A;
const GLB_BIN: u32 = 0x004E_4942;
const KHR_DRACO: &str = "KHR_draco_mesh_compression";
const EXT_MESHOPT: &str = "EXT_meshopt_compression";
const KHR_MESHOPT: &str = "KHR_meshopt_compression";

/// Largest accepted document or external resource, in bytes.
const MAX_FILE: usize = 1 << 30;
const MAX_RESOURCE: usize = 1 << 30;
/// Largest number of floats one accessor may decode to.
const MAX_FLOATS: usize = 1 << 28;
/// Draco's own decode ceilings, so a stream header cannot ask for unbounded memory.
const MAX_POINTS: u64 = 1 << 28;
const MAX_FACES: u64 = 1 << 28;
const MAX_DECODED: u64 = 1 << 30;

/// A glTF or GLB file with its JSON document, read on demand.
pub(super) struct Input {
    /// The parsed glTF JSON.
    pub root: Value,
    /// The document's directory, which relative uris resolve against.
    dir: PathBuf,
    /// The GLB BIN chunk, which backs the first buffer when it has no uri.
    bin: Option<Bytes>,
    buffers: RefCell<HashMap<usize, Bytes>>,
    views: RefCell<HashMap<usize, Bytes>>,
    decoded: RefCell<HashMap<(usize, usize), Rc<PackedGeometry>>>,
}

/// Bytes shared from a buffer or decoded stream, so reading a view copies nothing.
#[derive(Clone)]
struct Bytes {
    data: Rc<Vec<u8>>,
    start: usize,
    end: usize,
}

impl Bytes {
    fn owned(data: Vec<u8>) -> Self {
        let end = data.len();
        Self {
            data: Rc::new(data),
            start: 0,
            end,
        }
    }

    fn range(data: Rc<Vec<u8>>, start: usize, end: usize) -> Self {
        Self { data, start, end }
    }

    fn as_slice(&self) -> &[u8] {
        &self.data.as_slice()[self.start..self.end]
    }

    fn len(&self) -> usize {
        self.end - self.start
    }

    /// The sub-range `offset..offset + length`, when it lies inside these bytes.
    fn slice(&self, offset: usize, length: usize) -> Option<Self> {
        let end = offset.checked_add(length)?;
        if end > self.len() {
            return None;
        }
        Some(Self {
            data: Rc::clone(&self.data),
            start: self.start + offset,
            end: self.start + end,
        })
    }
}

/// One accessor's element layout.
struct Layout {
    id: usize,
    count: usize,
    components: usize,
    comp: Comp,
    normalized: bool,
    /// Bytes per element, including the column padding MAT2 and MAT3 require.
    element: usize,
    /// For matrix types, the components and padded bytes of one column.
    column: Option<(usize, usize)>,
}

impl Layout {
    fn offset(&self, component: usize) -> usize {
        match self.column {
            Some((per_column, column)) => {
                (component / per_column) * column + (component % per_column) * self.comp.size()
            }
            None => component * self.comp.size(),
        }
    }
}

/// One accessor element's bytes, with its stride within the view.
struct Source {
    bytes: Bytes,
    base: usize,
    stride: usize,
}

/// A glTF component type, as far as an accessor or Draco stream can use it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Comp {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
}

impl Comp {
    /// A glTF core `componentType`; `5124` and the wider types are not glTF 2.0.
    fn parse(code: u64) -> Option<Self> {
        Some(match code {
            5120 => Self::I8,
            5121 => Self::U8,
            5122 => Self::I16,
            5123 => Self::U16,
            5125 => Self::U32,
            5126 => Self::F32,
            _ => return None,
        })
    }

    /// A type a Draco stream may decode to, which includes quantized integers.
    fn decoded(kind: DracoType) -> Option<Self> {
        Some(match kind {
            DracoType::I8 => Self::I8,
            DracoType::U8 => Self::U8,
            DracoType::I16 => Self::I16,
            DracoType::U16 => Self::U16,
            DracoType::I32 => Self::I32,
            DracoType::U32 => Self::U32,
            DracoType::F32 => Self::F32,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
        }
    }

    fn read(self, bytes: &[u8]) -> f32 {
        match self {
            Self::I8 => f32::from(bytes[0] as i8),
            Self::U8 => f32::from(bytes[0]),
            Self::I16 => f32::from(i16::from_le_bytes([bytes[0], bytes[1]])),
            Self::U16 => f32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
            Self::I32 => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
            Self::U32 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
            Self::F32 => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        }
    }

    fn read_u32(self, bytes: &[u8]) -> Result<u32> {
        Ok(match self {
            Self::U8 => u32::from(bytes[0]),
            Self::U16 => u32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
            Self::U32 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            _ => return Err("an index needs an unsigned integer component type".into()),
        })
    }

    /// glTF's normalized integer mapping; other component types are left alone.
    fn normalize(self, values: &mut [f32]) {
        match self {
            Self::I8 => {
                for value in values {
                    *value = (*value / 127.0).max(-1.0);
                }
            }
            Self::U8 => {
                for value in values {
                    *value /= 255.0;
                }
            }
            Self::I16 => {
                for value in values {
                    *value = (*value / 32767.0).max(-1.0);
                }
            }
            Self::U16 => {
                for value in values {
                    *value /= 65535.0;
                }
            }
            _ => {}
        }
    }
}

impl Input {
    /// Read a `.gltf` or `.glb` file, its JSON document and its BIN chunk.
    pub(super) fn open(path: &Path) -> Result<Self> {
        let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("{} is not a file", path.display()));
        }
        if meta.len() > MAX_FILE as u64 {
            return Err(format!(
                "{} is {} bytes, above the {MAX_FILE} byte limit",
                path.display(),
                meta.len()
            ));
        }
        let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if data.len() > MAX_FILE {
            return Err(format!("{} is too large", path.display()));
        }
        let file = Rc::new(data);
        let (root, bin) = if file.starts_with(b"glTF") {
            let (root, bin) = glb(&file)?;
            (
                root,
                bin.map(|(start, end)| Bytes::range(Rc::clone(&file), start, end)),
            )
        } else {
            (json(&file)?, None)
        };
        if root["asset"]["version"] != "2.0" {
            return Err("expected glTF asset.version 2.0".into());
        }
        if let Some(required) = root.get("extensionsRequired") {
            for value in required.as_array().ok_or("invalid extensionsRequired")? {
                if !root["extensionsUsed"]
                    .as_array()
                    .is_some_and(|used| used.contains(value))
                {
                    return Err(format!("required extension {value} not in extensionsUsed"));
                }
                match value.as_str().ok_or("invalid required extension name")? {
                    "KHR_materials_pbrSpecularGlossiness"
                    | "KHR_lights_punctual"
                    | "KHR_materials_unlit"
                    | "KHR_texture_transform"
                    | "KHR_materials_clearcoat"
                    | "KHR_mesh_quantization"
                    | "EXT_meshopt_compression"
                    | "KHR_meshopt_compression"
                    | "EXT_mesh_gpu_instancing"
                    | "KHR_draco_mesh_compression"
                    | "KHR_materials_variants"
                    | "KHR_materials_emissive_strength"
                    | "KHR_materials_transmission"
                    | "KHR_materials_specular"
                    | "KHR_materials_sheen"
                    | "KHR_materials_ior"
                    | "KHR_animation_pointer"
                    | "KHR_materials_volume"
                    | "EXT_texture_webp"
                    | "KHR_texture_basisu"
                    | "KHR_materials_anisotropy"
                    | "KHR_materials_dispersion"
                    | "KHR_materials_iridescence"
                    | "KHR_gaussian_splatting" => (),
                    other => return Err(format!("unsupported required extension: {other}")),
                }
            }
        }
        let dir = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .to_path_buf();
        let input = Self {
            root,
            dir,
            bin,
            buffers: RefCell::new(HashMap::new()),
            views: RefCell::new(HashMap::new()),
            decoded: RefCell::new(HashMap::new()),
        };
        let absent = input.root["buffers"][0]
            .get("uri")
            .filter(|uri| !uri.is_null())
            .is_none();
        if let Some(bin) = &input.bin
            && absent
        {
            input.buffers.borrow_mut().insert(0, bin.clone());
        }
        Ok(input)
    }

    /// Accessor `id` as `count` elements of `width` floats each.
    pub(super) fn floats(&self, id: usize, width: usize) -> Result<Vec<f32>> {
        let (values, components) = self.raw(id)?;
        if width == 0 || width > components {
            return Err(format!(
                "accessor {id} has {components} components, not {width}"
            ));
        }
        if width == components {
            return Ok(values);
        }
        let mut out = Vec::with_capacity(values.len() / components * width);
        for element in values.chunks_exact(components) {
            out.extend_from_slice(&element[..width]);
        }
        Ok(out)
    }

    /// Accessor `id` as triangle or line indices.
    pub(super) fn indices(&self, id: usize) -> Result<Vec<u32>> {
        let accessor = self.accessor(id)?;
        if let Some((geometry, semantic)) = self.draco(id)? {
            if semantic.is_some() {
                return Err(format!(
                    "accessor {id} holds vertex attributes, not indices"
                ));
            }
            let indices = geometry
                .indices()
                .ok_or_else(|| format!("the Draco stream of accessor {id} has no indices"))?;
            let comp = Comp::decoded(indices.component_type())
                .ok_or_else(|| format!("accessor {id} has an unsupported Draco index type"))?;
            let size = comp.size();
            let bytes = indices.bytes();
            let mut out = Vec::with_capacity(indices.count());
            for element in 0..indices.count() {
                out.push(comp.read_u32(slice_at(bytes, element * size, size)?)?);
            }
            return Ok(out);
        }
        let layout = self.layout(id)?;
        if layout.components != 1 || !matches!(layout.comp, Comp::U8 | Comp::U16 | Comp::U32) {
            return Err(format!(
                "accessor {id} is not an unsigned integer index accessor"
            ));
        }
        let mut out = match self.source(accessor, &layout)? {
            Some(source) => self.read_indices(&source, &layout)?,
            None => vec![0; layout.count],
        };
        if accessor["sparse"].is_object() {
            let (list, bytes, base) = self.sparse_pairs(&layout, &accessor["sparse"])?;
            let data = bytes.as_slice();
            for (position, &element) in list.iter().enumerate() {
                let at = base + position * layout.element;
                let slice = slice_at(data, at, layout.comp.size())?;
                out[element] = layout.comp.read_u32(slice)?;
            }
        }
        Ok(out)
    }

    /// The encoded bytes of image `id`: a data uri, an external file or a buffer view.
    pub(super) fn image(&self, id: usize) -> Result<Vec<u8>> {
        let image = self.root["images"]
            .as_array()
            .and_then(|images| images.get(id))
            .ok_or_else(|| format!("image {id} does not exist"))?;
        let bytes = if let Some(uri) = image.get("uri").filter(|uri| !uri.is_null()) {
            let uri = uri
                .as_str()
                .ok_or_else(|| format!("image {id} has a non-string uri"))?;
            self.resource(uri)?
        } else if image.get("bufferView").is_some() {
            self.view(number(image, "bufferView")?)?
        } else {
            return Err(format!("image {id} has neither uri nor bufferView"));
        };
        if bytes.len() > MAX_RESOURCE {
            return Err(format!("image {id} is too large"));
        }
        Ok(bytes.as_slice().to_vec())
    }

    fn accessor(&self, id: usize) -> Result<&Value> {
        self.root["accessors"]
            .as_array()
            .and_then(|accessors| accessors.get(id))
            .ok_or_else(|| format!("accessor {id} does not exist"))
    }

    /// Decode accessor `id` to raw floats, before any normalized conversion.
    fn raw(&self, id: usize) -> Result<(Vec<f32>, usize)> {
        let accessor = self.accessor(id)?;
        if let Some((geometry, semantic)) = self.draco(id)? {
            let semantic =
                semantic.ok_or_else(|| format!("accessor {id} holds indices, not floats"))?;
            let attribute = geometry
                .attributes()
                .iter()
                .find(|attribute| attribute.semantic() == semantic.as_str())
                .ok_or_else(|| format!("the Draco stream has no '{semantic}' attribute"))?;
            return decoded_attribute(attribute);
        }
        let layout = self.layout(id)?;
        let mut values = match self.source(accessor, &layout)? {
            Some(source) => self.read_floats(&source, &layout)?,
            None => vec![0.0; layout.count * layout.components],
        };
        if accessor["sparse"].is_object() {
            let (list, bytes, base) = self.sparse_pairs(&layout, &accessor["sparse"])?;
            let data = bytes.as_slice();
            for (position, &element) in list.iter().enumerate() {
                let at = base + position * layout.element;
                for component in 0..layout.components {
                    let slice = slice_at(data, at + layout.offset(component), layout.comp.size())?;
                    values[element * layout.components + component] = layout.comp.read(slice);
                }
            }
        }
        if layout.normalized {
            layout.comp.normalize(&mut values);
        }
        Ok((values, layout.components))
    }

    fn layout(&self, id: usize) -> Result<Layout> {
        let accessor = self.accessor(id)?;
        let count = number(accessor, "count")?;
        let kind = accessor["type"]
            .as_str()
            .ok_or_else(|| format!("accessor {id} has no type"))?;
        let (components, columns) =
            shape(kind).ok_or_else(|| format!("accessor {id} has an unknown type '{kind}'"))?;
        let code = number(accessor, "componentType")? as u64;
        let comp = Comp::parse(code)
            .ok_or_else(|| format!("accessor {id} has an unsupported componentType {code}"))?;
        if count
            .checked_mul(components)
            .is_none_or(|values| values > MAX_FLOATS)
        {
            return Err(format!("accessor {id} is too large to decode"));
        }
        let column = (columns > 1).then(|| {
            let per_column = components / columns;
            (per_column, (per_column * comp.size()).next_multiple_of(4))
        });
        let element = match column {
            Some((per_column, width)) => width * (components / per_column),
            None => components * comp.size(),
        };
        Ok(Layout {
            id,
            count,
            components,
            comp,
            normalized: accessor["normalized"].as_bool().unwrap_or(false),
            element,
            column,
        })
    }

    /// The span of view bytes accessor `id` reads, or `None` when it has no bufferView.
    fn source(&self, accessor: &Value, layout: &Layout) -> Result<Option<Source>> {
        let Some(view) = accessor["bufferView"].as_u64() else {
            return Ok(None);
        };
        let view = usize::try_from(view)
            .map_err(|_| format!("accessor {} has an oversized bufferView", layout.id))?;
        let bytes = self.view(view)?;
        let stride = self.view_stride(view, layout.element)?;
        let base = offset(accessor, "byteOffset")?;
        let span = if layout.count == 0 {
            0
        } else {
            (layout.count - 1)
                .checked_mul(stride)
                .and_then(|span| span.checked_add(layout.element))
                .ok_or_else(|| format!("accessor {} has an oversized span", layout.id))?
        };
        let end = base
            .checked_add(span)
            .ok_or_else(|| format!("accessor {} has an oversized offset", layout.id))?;
        if end > bytes.len() {
            return Err(format!(
                "accessor {} reads {end} bytes from a {}-byte bufferView {view}",
                layout.id,
                bytes.len()
            ));
        }
        Ok(Some(Source {
            bytes,
            base,
            stride,
        }))
    }

    fn view_stride(&self, view: usize, element: usize) -> Result<usize> {
        let value = &self.root["bufferViews"][view];
        let extensions = &value["extensions"];
        let stride = value["byteStride"].as_u64().or_else(|| {
            extensions
                .get(EXT_MESHOPT)
                .or_else(|| extensions.get(KHR_MESHOPT))
                .and_then(|meshopt| meshopt["byteStride"].as_u64())
        });
        let Some(stride) = stride else {
            return Ok(element);
        };
        let stride = usize::try_from(stride)
            .map_err(|_| format!("bufferView {view} has an oversized byteStride"))?;
        if stride < element {
            return Err(format!(
                "bufferView {view} byteStride {stride} is smaller than its {element}-byte elements"
            ));
        }
        Ok(stride)
    }

    fn read_floats(&self, source: &Source, layout: &Layout) -> Result<Vec<f32>> {
        let bytes = source.bytes.as_slice();
        let mut values = Vec::with_capacity(layout.count * layout.components);
        for element in 0..layout.count {
            let base = source.base + element * source.stride;
            for component in 0..layout.components {
                let slice = slice_at(bytes, base + layout.offset(component), layout.comp.size())?;
                values.push(layout.comp.read(slice));
            }
        }
        Ok(values)
    }

    fn read_indices(&self, source: &Source, layout: &Layout) -> Result<Vec<u32>> {
        let bytes = source.bytes.as_slice();
        let mut values = Vec::with_capacity(layout.count);
        for element in 0..layout.count {
            let at = source.base + element * source.stride;
            let slice = slice_at(bytes, at, layout.comp.size())?;
            values.push(layout.comp.read_u32(slice)?);
        }
        Ok(values)
    }

    /// Sparse indices and the view holding their replacement elements.
    fn sparse_pairs(&self, layout: &Layout, sparse: &Value) -> Result<(Vec<usize>, Bytes, usize)> {
        let count = number(sparse, "count")?;
        if count > layout.count {
            return Err(format!(
                "accessor {} has {count} sparse elements for {} values",
                layout.id, layout.count
            ));
        }
        if count == 0 {
            return Ok((Vec::new(), Bytes::owned(Vec::new()), 0));
        }
        let indices = sparse
            .get("indices")
            .ok_or_else(|| format!("accessor {}: sparse.indices is missing", layout.id))?;
        let values = sparse
            .get("values")
            .ok_or_else(|| format!("accessor {}: sparse.values is missing", layout.id))?;
        let comp = match Comp::parse(number(indices, "componentType")? as u64) {
            Some(comp @ (Comp::U8 | Comp::U16 | Comp::U32)) => comp,
            _ => {
                return Err(format!(
                    "accessor {} has an unsupported sparse index type",
                    layout.id
                ));
            }
        };
        let index_view = self.view(number(indices, "bufferView")?)?;
        let index_base = offset(indices, "byteOffset")?;
        let index_size = comp.size();
        let span = count
            .checked_mul(index_size)
            .ok_or_else(|| format!("accessor {} has oversized sparse indices", layout.id))?;
        let end = index_base
            .checked_add(span)
            .ok_or_else(|| format!("accessor {} has oversized sparse indices", layout.id))?;
        if end > index_view.len() {
            return Err(format!(
                "accessor {}: sparse indices exceed their bufferView",
                layout.id
            ));
        }
        let index_bytes = index_view.as_slice();
        let mut list = Vec::with_capacity(count);
        for element in 0..count {
            let at = index_base + element * index_size;
            let index = comp.read_u32(slice_at(index_bytes, at, index_size)?)? as usize;
            if index >= layout.count {
                return Err(format!(
                    "accessor {}: sparse index {index} is out of range",
                    layout.id
                ));
            }
            list.push(index);
        }
        let value_view = self.view(number(values, "bufferView")?)?;
        let value_base = offset(values, "byteOffset")?;
        let span = count
            .checked_mul(layout.element)
            .ok_or_else(|| format!("accessor {} has oversized sparse values", layout.id))?;
        let end = value_base
            .checked_add(span)
            .ok_or_else(|| format!("accessor {} has oversized sparse values", layout.id))?;
        if end > value_view.len() {
            return Err(format!(
                "accessor {}: sparse values exceed their bufferView",
                layout.id
            ));
        }
        Ok((list, value_view, value_base))
    }

    fn buffer(&self, index: usize) -> Result<Bytes> {
        if let Some(bytes) = self.buffers.borrow().get(&index) {
            return Ok(bytes.clone());
        }
        let buffer = self.root["buffers"]
            .as_array()
            .and_then(|buffers| buffers.get(index))
            .ok_or_else(|| format!("buffer {index} does not exist"))?;
        let length = number(buffer, "byteLength")?;
        if length > MAX_RESOURCE {
            return Err(format!(
                "buffer {index} declares {length} bytes, above the {MAX_RESOURCE} byte limit"
            ));
        }
        let bytes = if let Some(uri) = buffer.get("uri").filter(|uri| !uri.is_null()) {
            let uri = uri
                .as_str()
                .ok_or_else(|| format!("buffer {index} has a non-string uri"))?;
            let bytes = self.resource(uri)?;
            if bytes.len() < length {
                return Err(format!(
                    "buffer {index} has {} bytes but declares {length}",
                    bytes.len()
                ));
            }
            bytes
        } else {
            if index != 0 {
                return Err(format!("buffer {index} has no uri"));
            }
            let bin = self.bin.as_ref().ok_or_else(|| {
                format!("buffer {index} has no uri and the file has no BIN chunk")
            })?;
            if bin.len() < length {
                return Err(format!(
                    "the BIN chunk has {} bytes but buffer {index} declares {length}",
                    bin.len()
                ));
            }
            bin.clone()
        };
        self.buffers.borrow_mut().insert(index, bytes.clone());
        Ok(bytes)
    }

    fn view(&self, index: usize) -> Result<Bytes> {
        if let Some(bytes) = self.views.borrow().get(&index) {
            return Ok(bytes.clone());
        }
        let view = self.root["bufferViews"]
            .as_array()
            .and_then(|views| views.get(index))
            .ok_or_else(|| format!("bufferView {index} does not exist"))?;
        let bytes = match self.decode_meshopt(view, index)? {
            Some(bytes) => bytes,
            None => {
                let buffer = self.buffer(number(view, "buffer")?)?;
                let offset = offset(view, "byteOffset")?;
                let length = number(view, "byteLength")?;
                buffer
                    .slice(offset, length)
                    .ok_or_else(|| format!("bufferView {index} is outside its buffer"))?
            }
        };
        self.views.borrow_mut().insert(index, bytes.clone());
        Ok(bytes)
    }

    /// Decode a meshopt stream into the view's uncompressed bytes, when it is compressed.
    fn decode_meshopt(&self, view: &Value, index: usize) -> Result<Option<Bytes>> {
        let extensions = &view["extensions"];
        let Some(extension) = extensions
            .get(EXT_MESHOPT)
            .or_else(|| extensions.get(KHR_MESHOPT))
        else {
            return Ok(None);
        };
        let buffer = self.buffer(offset(extension, "buffer")?)?;
        let stream = buffer
            .slice(
                offset(extension, "byteOffset")?,
                number(extension, "byteLength")?,
            )
            .ok_or_else(|| format!("bufferView {index} meshopt stream is outside its buffer"))?;
        let stride = number(extension, "byteStride")?;
        let count = number(extension, "count")?;
        let mode = extension["mode"]
            .as_str()
            .ok_or_else(|| format!("bufferView {index} has no meshopt mode"))?;
        let size = count
            .checked_mul(stride)
            .filter(|size| *size <= MAX_RESOURCE)
            .ok_or_else(|| format!("bufferView {index} decodes to too many bytes"))?;
        let source = stream.as_slice();
        let mut out = vec![0u8; size];
        match mode {
            "ATTRIBUTES" => {
                if !(4..=256).contains(&stride) || stride % 4 != 0 {
                    return Err(format!(
                        "bufferView {index} has meshopt attribute stride {stride}"
                    ));
                }
                meshopt::decode_vertex_buffer(&mut out, count, stride, source, source.len())
                    .map_err(|e| format!("bufferView {index} meshopt: {e}"))?;
                let filter = extension["filter"].as_str().unwrap_or("NONE");
                let filtered = match filter {
                    "NONE" => Ok(()),
                    "OCTAHEDRAL" => meshopt::decode_filter_oct(&mut out, count, stride),
                    "QUATERNION" => meshopt::decode_filter_quat(&mut out, count, stride),
                    "EXPONENTIAL" => meshopt::decode_filter_exp(&mut out, count, stride),
                    "COLOR" => meshopt::decode_filter_color(&mut out, count, stride),
                    other => {
                        return Err(format!(
                            "bufferView {index} has an unknown meshopt filter '{other}'"
                        ));
                    }
                };
                filtered.map_err(|e| format!("bufferView {index} meshopt filter: {e}"))?;
            }
            "TRIANGLES" | "INDICES" => {
                if stride != 2 && stride != 4 {
                    return Err(format!(
                        "bufferView {index} has meshopt index stride {stride}"
                    ));
                }
                decode_stream(&mut out, count, stride, source, mode == "TRIANGLES")
                    .map_err(|e| format!("bufferView {index} meshopt: {e}"))?;
            }
            other => {
                return Err(format!(
                    "bufferView {index} has an unknown meshopt mode '{other}'"
                ));
            }
        }
        Ok(Some(Bytes::owned(out)))
    }

    /// The Draco geometry of the primitive holding accessor `id`, if one does.
    fn draco(&self, id: usize) -> Result<Option<(Rc<PackedGeometry>, Option<String>)>> {
        let Some(meshes) = self.root["meshes"].as_array() else {
            return Ok(None);
        };
        for (mesh, value) in meshes.iter().enumerate() {
            let Some(primitives) = value["primitives"].as_array() else {
                continue;
            };
            for (primitive, value) in primitives.iter().enumerate() {
                let extension = &value["extensions"][KHR_DRACO];
                if !extension.is_object() {
                    continue;
                }
                if let Some(attributes) = value["attributes"].as_object() {
                    for (semantic, accessor) in attributes {
                        if accessor.as_u64() == Some(id as u64)
                            && extension["attributes"].get(semantic).is_some()
                        {
                            let geometry = self.decode_draco(mesh, primitive, value)?;
                            return Ok(Some((geometry, Some(semantic.clone()))));
                        }
                    }
                }
                if value["indices"].as_u64() == Some(id as u64) {
                    let geometry = self.decode_draco(mesh, primitive, value)?;
                    return Ok(Some((geometry, None)));
                }
            }
        }
        Ok(None)
    }

    fn decode_draco(
        &self,
        mesh: usize,
        primitive: usize,
        value: &Value,
    ) -> Result<Rc<PackedGeometry>> {
        if let Some(geometry) = self.decoded.borrow().get(&(mesh, primitive)) {
            return Ok(Rc::clone(geometry));
        }
        let extension = &value["extensions"][KHR_DRACO];
        let text = serde_json::to_vec(extension)
            .map_err(|e| format!("mesh {mesh}, primitive {primitive}: {e}"))?;
        let parsed = JsonValue::parse(&text)
            .map_err(|e| format!("mesh {mesh}, primitive {primitive}: {e}"))?;
        let extension = DracoPrimitiveExtension::from_json(&parsed)
            .map_err(|e| format!("mesh {mesh}, primitive {primitive}: {e}"))?;
        let payload = self.view(extension.buffer_view())?;
        let mut limits = DecodeLimits::default();
        limits.max_points = MAX_POINTS;
        limits.max_faces = MAX_FACES;
        limits.max_decoded_bytes = MAX_DECODED;
        let mut contract = DracoPrimitiveContract::new()
            .with_limits(limits)
            .with_mesh_quantization(true);
        if let Some(mode) = value["mode"].as_u64() {
            let mode = PrimitiveMode::from_gltf(
                u32::try_from(mode)
                    .map_err(|_| format!("mesh {mesh}, primitive {primitive}: mode {mode}"))?,
            )
            .ok_or_else(|| format!("mesh {mesh}, primitive {primitive}: mode {mode}"))?;
            contract = contract.with_mode(mode);
        }
        if let Some(attributes) = value["attributes"].as_object() {
            for (semantic, accessor) in attributes {
                let accessor = usize::try_from(accessor.as_u64().ok_or_else(|| {
                    format!("mesh {mesh}, primitive {primitive}: attribute {semantic}")
                })?)
                .map_err(|_| format!("mesh {mesh}, primitive {primitive}: attribute {semantic}"))?;
                let layout = self.layout(accessor)?;
                contract = contract.with_attribute(
                    semantic.clone(),
                    layout.count as u64,
                    layout.normalized,
                );
            }
        }
        if let Some(indices) = value["indices"].as_u64() {
            let indices = usize::try_from(indices)
                .map_err(|_| format!("mesh {mesh}, primitive {primitive}: indices"))?;
            contract = contract.with_indices(self.layout(indices)?.count as u64);
        }
        let geometry = extension
            .decode(payload.as_slice(), &contract)
            .map_err(|e| format!("mesh {mesh}, primitive {primitive}: {e}"))?;
        let geometry = Rc::new(geometry);
        self.decoded
            .borrow_mut()
            .insert((mesh, primitive), Rc::clone(&geometry));
        Ok(geometry)
    }

    /// An external or data uri's bytes.
    fn resource(&self, uri: &str) -> Result<Bytes> {
        if let Some(rest) = uri.strip_prefix("data:") {
            return data_uri(rest);
        }
        let path = self.file_resource(uri)?;
        let data = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if data.len() > MAX_RESOURCE {
            return Err(format!("{} is too large", path.display()));
        }
        Ok(Bytes::owned(data))
    }

    pub(super) fn file_resource(&self, uri: &str) -> Result<PathBuf> {
        let path = self.locate(uri)?;
        let meta = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("{} is not a file", path.display()));
        }
        if meta.len() > MAX_RESOURCE as u64 {
            return Err(format!("{} is too large", path.display()));
        }
        Ok(path)
    }

    /// The path a relative uri names, confined to the document's directory.
    fn locate(&self, uri: &str) -> Result<PathBuf> {
        let relative = unescape(uri)?;
        if relative.is_empty() {
            return Err("an empty uri".into());
        }
        if relative.contains('\\')
            || relative.contains('?')
            || relative.contains('#')
            || relative.starts_with('/')
            || relative.bytes().any(|byte| byte < 0x20)
        {
            return Err(format!("unsafe uri '{uri}'"));
        }
        let mut path = self.dir.clone();
        let mut depth = 0usize;
        for part in relative.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    if depth == 0 {
                        return Err(format!("uri '{uri}' escapes the glTF directory"));
                    }
                    path.pop();
                    depth -= 1;
                }
                part => {
                    if part.contains(':') && depth == 0 {
                        return Err(format!("uri '{uri}' is not a relative path"));
                    }
                    path.push(part);
                    depth += 1;
                }
            }
        }
        if depth == 0 {
            return Err(format!("uri '{uri}' names no file"));
        }
        let resolved = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !resolved.starts_with(self.dir.canonicalize().map_err(|e| e.to_string())?) {
            return Err("resource is outside the model directory".into());
        }
        Ok(resolved)
    }
}

/// Parse a GLB: its JSON chunk and the span of its BIN chunk.
fn glb(data: &[u8]) -> Result<(Value, Option<(usize, usize)>)> {
    if data.len() < 12 {
        return Err("the GLB header is truncated".into());
    }
    if u32_at(data, 4)? != 2 {
        return Err("expected GLB version 2".into());
    }
    let length = u32_at(data, 8)? as usize;
    if length < 20 || length > data.len() {
        return Err(format!(
            "the GLB length {length} does not fit its {} bytes",
            data.len()
        ));
    }
    let mut position = 12;
    let mut document = None;
    let mut bin = None;
    while position < length {
        let chunk_length = u32_at(data, position)? as usize;
        let kind = u32_at(data, position + 4)?;
        if !chunk_length.is_multiple_of(4) {
            return Err(format!(
                "the GLB chunk length {chunk_length} is not a multiple of four"
            ));
        }
        let start = position + 8;
        let end = start
            .checked_add(chunk_length)
            .filter(|end| *end <= length)
            .ok_or("a GLB chunk exceeds the file")?;
        match kind {
            GLB_JSON => {
                if document.is_some() {
                    return Err("the GLB has more than one JSON chunk".into());
                }
                if bin.is_some() {
                    return Err("the GLB JSON chunk does not come first".into());
                }
                let chunk = &data[start..end];
                let end = chunk
                    .iter()
                    .rposition(|byte| !matches!(*byte, b' ' | b'\0'))
                    .map_or(0, |index| index + 1);
                document = Some(json(&chunk[..end])?);
            }
            GLB_BIN => {
                if document.is_none() {
                    return Err("the GLB BIN chunk precedes the JSON chunk".into());
                }
                if bin.replace((start, end)).is_some() {
                    return Err("the GLB has more than one BIN chunk".into());
                }
            }
            _ => {}
        }
        position = end;
    }
    document
        .map(|document| (document, bin))
        .ok_or_else(|| "the GLB has no JSON chunk".into())
}

fn json(bytes: &[u8]) -> Result<Value> {
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let root: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("invalid glTF JSON: {e}"))?;
    if !root.is_object() {
        return Err("the glTF document is not a JSON object".into());
    }
    Ok(root)
}

fn data_uri(rest: &str) -> Result<Bytes> {
    let (head, payload) = rest.split_once(',').ok_or("a malformed data uri")?;
    if !head
        .rsplit(';')
        .next()
        .is_some_and(|part| part.eq_ignore_ascii_case("base64"))
    {
        return Err("only base64 data uris are supported".into());
    }
    if payload.len() > MAX_RESOURCE / 3 * 4 {
        return Err("a data uri is too large".into());
    }
    let payload: String = payload
        .chars()
        .filter(|character| !character.is_ascii_whitespace())
        .collect();
    let body = payload.trim_end_matches('=');
    let padding = (4 - body.len() % 4) % 4;
    let mut encoded = String::with_capacity(body.len() + padding);
    encoded.push_str(body);
    for _ in 0..padding {
        encoded.push('=');
    }
    let data = STANDARD
        .decode(encoded.as_bytes())
        .map_err(|e| format!("invalid base64 data uri: {e}"))?;
    Ok(Bytes::owned(data))
}

/// Percent-decode a uri's bytes.
fn unescape(uri: &str) -> Result<String> {
    let raw = uri.as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut index = 0;
    while index < raw.len() {
        if raw[index] == b'%' {
            let digits = raw
                .get(index + 1..index + 3)
                .ok_or_else(|| format!("uri '{uri}' has a truncated escape"))?;
            let byte = std::str::from_utf8(digits)
                .ok()
                .filter(|digits| digits.bytes().all(|byte| byte.is_ascii_hexdigit()))
                .and_then(|digits| u8::from_str_radix(digits, 16).ok())
                .ok_or_else(|| format!("uri '{uri}' has an invalid escape"))?;
            out.push(byte);
            index += 3;
        } else {
            out.push(raw[index]);
            index += 1;
        }
    }
    String::from_utf8(out).map_err(|_| format!("uri '{uri}' is not UTF-8"))
}

/// A decoded Draco attribute as raw floats, plus its component count.
fn decoded_attribute(attribute: &PackedAttribute) -> Result<(Vec<f32>, usize)> {
    let components = usize::from(attribute.components());
    let comp = Comp::decoded(attribute.component_type()).ok_or_else(|| {
        format!(
            "Draco attribute '{}' has an unsupported component type",
            attribute.semantic()
        )
    })?;
    let size = comp.size();
    let bytes = attribute.bytes();
    let count = attribute.count();
    let values = count
        .checked_mul(components)
        .ok_or_else(|| format!("Draco attribute '{}' is too large", attribute.semantic()))?;
    let mut out = Vec::with_capacity(values);
    for element in 0..count {
        for component in 0..components {
            let at = (element * components + component) * size;
            out.push(comp.read(slice_at(bytes, at, size)?));
        }
    }
    if attribute.normalized() {
        comp.normalize(&mut out);
    }
    Ok((out, components))
}

/// Decode a meshopt index stream into the view's `stride`-wide little-endian bytes.
fn decode_stream(
    out: &mut [u8],
    count: usize,
    stride: usize,
    source: &[u8],
    triangles: bool,
) -> std::result::Result<(), meshopt::Error> {
    if stride == 2 {
        let mut values = vec![0u16; count];
        if triangles {
            meshopt::decode_index_buffer(&mut values, count, source, source.len())?;
        } else {
            meshopt::decode_index_sequence(&mut values, count, source, source.len())?;
        }
        for (chunk, value) in out.as_chunks_mut::<2>().0.iter_mut().zip(values) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
    } else {
        let mut values = vec![0u32; count];
        if triangles {
            meshopt::decode_index_buffer(&mut values, count, source, source.len())?;
        } else {
            meshopt::decode_index_sequence(&mut values, count, source, source.len())?;
        }
        for (chunk, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
    }
    Ok(())
}

/// The scalar components and columns of an accessor type.
fn shape(kind: &str) -> Option<(usize, usize)> {
    Some(match kind {
        "SCALAR" => (1, 1),
        "VEC2" => (2, 1),
        "VEC3" => (3, 1),
        "VEC4" => (4, 1),
        "MAT2" => (4, 2),
        "MAT3" => (9, 3),
        "MAT4" => (16, 4),
        _ => return None,
    })
}

/// A required non-negative integer member.
fn number(value: &Value, key: &str) -> Result<usize> {
    let raw = value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("'{key}' must be a non-negative integer"))?;
    usize::try_from(raw).map_err(|_| format!("'{key}' is too large"))
}

/// An optional non-negative integer member, zero when it is absent.
fn offset(value: &Value, key: &str) -> Result<usize> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(_) => number(value, key),
    }
}

fn u32_at(data: &[u8], at: usize) -> Result<u32> {
    let bytes = slice_at(data, at, 4)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn slice_at(bytes: &[u8], offset: usize, size: usize) -> Result<&[u8]> {
    bytes
        .get(offset..)
        .and_then(|rest| rest.get(..size))
        .ok_or_else(|| "the accessor data is truncated".to_string())
}
