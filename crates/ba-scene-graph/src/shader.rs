//! BSG1 material shader graph codec and strict validator.
//!
//! This module implements the pinned, small reflected Cycles shader allowlist
//! and the canonical graph/string-table wire format from the BSG1 contract.

use crate::wire::{Codec, slab_hash, take};
use crate::{Error, H};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub mod probe;
mod reflected;
mod registry;
pub use registry::REGISTRY;
pub use reflected::REGISTRY as REFLECTED_REGISTRY;

/// Extra references carry distinct stream contracts, even though both
/// payloads have kind 13. A LUT is not interchangeable with an encoded image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Resource {
    Image(H),
    Ramp(H),
}

#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    Bool,
    I32,
    U32,
    F32,
    F2,
    Color,
    Vector,
    Closure,
    Enum,
    Str,
    Affine,
    Asset,
    Array,
    U64,
}

/// Linkable socket classes in the compact registry. Non-linkable settings
/// such as enum properties do not have a link kind.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LinkKind {
    Integer,
    Float,
    Color,
    Vector,
    Closure,
}

impl Ty {
    fn tag(self) -> Option<u16> {
        match self {
            Ty::Bool => Some(1),
            Ty::I32 => Some(2),
            Ty::U32 => Some(3),
            Ty::F32 => Some(4),
            Ty::F2 => Some(5),
            Ty::Color | Ty::Vector => Some(6),
            Ty::Enum => Some(7),
            Ty::Str => Some(8),
            Ty::Affine => Some(9),
            Ty::Asset => Some(10),
            Ty::Array => Some(11),
            Ty::U64 => Some(12),
            Ty::Closure => None,
        }
    }

    fn size(self) -> Option<usize> {
        match self {
            Ty::Bool => Some(1),
            Ty::I32 | Ty::U32 | Ty::F32 | Ty::Enum | Ty::Str => Some(4),
            Ty::F2 | Ty::U64 => Some(8),
            Ty::Color | Ty::Vector => Some(12),
            Ty::Asset | Ty::Array => Some(32),
            Ty::Affine => Some(48),
            Ty::Closure => None,
        }
    }

    fn link_kind(self) -> Option<LinkKind> {
        match self {
            Ty::F32 => Some(LinkKind::Float),
            Ty::Color => Some(LinkKind::Color),
            Ty::Vector => Some(LinkKind::Vector),
            Ty::Closure => Some(LinkKind::Closure),
            Ty::I32 => Some(LinkKind::Integer),
            Ty::Bool
            | Ty::U32
            | Ty::F2
            | Ty::Enum
            | Ty::Str
            | Ty::Affine
            | Ty::Asset
            | Ty::Array
            | Ty::U64 => None,
        }
    }
}

#[derive(Clone, Copy)]
struct InputSpec {
    name: &'static str,
    ty: Ty,
    required: bool,
    linkable: bool,
    enums: &'static [&'static str],
}

#[derive(Clone, Copy)]
struct OutputSpec {
    name: &'static str,
    ty: Ty,
}

#[derive(Clone, Copy)]
struct NodeSpec {
    name: &'static str,
    inputs: &'static [InputSpec],
    outputs: &'static [OutputSpec],
}

impl NodeSpec {
    fn output(&self, name: &str) -> Option<&OutputSpec> {
        self.outputs.iter().find(|s| s.name == name)
    }
}

const fn input(
    name: &'static str,
    ty: Ty,
    required: bool,
    linkable: bool,
    enums: &'static [&'static str],
) -> InputSpec {
    InputSpec {
        name,
        ty,
        required,
        linkable,
        enums,
    }
}
static OUT_INPUTS: &[InputSpec] = &[
    input("surface", Ty::Closure, true, true, &[]),
    input("volume", Ty::Closure, false, true, &[]),
    input("displacement", Ty::Vector, false, true, &[]),
];

static OUTPUT_SPEC: NodeSpec = NodeSpec {
    name: "output",
    inputs: OUT_INPUTS,
    outputs: &[],
};

fn explicit_spec(name: &str) -> Option<&'static NodeSpec> {
    registry::SPECS
        .iter()
        .chain(reflected::SPECS)
        .find(|spec| spec.name == name)
}

fn registry_hash() -> H {
    static HASH: std::sync::LazyLock<H> =
        std::sync::LazyLock::new(|| blake3::hash(REGISTRY.as_bytes()).into());
    *HASH
}

fn is_zero_h(h: &H) -> bool {
    h.iter().all(|&b| b == 0)
}

fn parse_strings(bytes: &[u8]) -> Result<Vec<&str>, Error> {
    let mut r = bytes;
    let count = u32::read(&mut r)? as usize;
    // Every entry needs at least a 4-byte length and a nonempty body.
    let mut out = Vec::with_capacity(count.min(r.len() / 5));
    let mut prev: Option<&str> = None;
    for _ in 0..count {
        let len = u32::read(&mut r)? as usize;
        if len == 0 {
            return Err(Error::Invalid("invalid string length"));
        }
        let raw = take(&mut r, len)?;
        let text = std::str::from_utf8(raw).map_err(|_| Error::Invalid("invalid UTF-8 string"))?;
        if text.contains('\0') {
            return Err(Error::Invalid("NUL in string"));
        }
        if let Some(last) = prev
            && text <= last
        {
            return Err(Error::Invalid("string table not sorted unique"));
        }
        prev = Some(text);
        out.push(text);
    }
    crate::require(r.is_empty(), "trailing shader bytes")?;
    Ok(out)
}

/// Validate a kind-14 string table slab.
pub fn validate_strings(bytes: &[u8]) -> Result<(), Error> {
    parse_strings(bytes).map(|_| ())
}

fn encode_strings(strings: &[String]) -> Result<Vec<u8>, Error> {
    let count = u32::try_from(strings.len()).map_err(|_| Error::Size)?;
    let total = strings.iter().try_fold(4usize, |n, text| {
        if text.is_empty() || text.contains('\0') {
            return Err(Error::Invalid("invalid string"));
        }
        let len = u32::try_from(text.len()).map_err(|_| Error::Size)?;
        let entry = (len as usize).checked_add(4).ok_or(Error::Size)?;
        n.checked_add(entry).ok_or(Error::Size)
    })?;
    let mut out = Vec::new();
    out.try_reserve_exact(total).map_err(|_| Error::Size)?;
    out.extend_from_slice(&count.to_le_bytes());
    for text in strings {
        let len = u32::try_from(text.len()).map_err(|_| Error::Size)?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Bool(bool),
    I32(i32),
    U32(u32),
    F32(f32),
    F2([f32; 2]),
    F3([f32; 3]),
    Enum(String),
    Str(String),
    Affine([f32; 12]),
    Asset(H),
    Array(H),
    U64(u64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub ty: &'static str,
    pub params: BTreeMap<&'static str, Value>,
}

impl Node {
    /// Resolve dynamic authoring names to static registry storage. Never intern
    /// caller strings globally, even when a graph is rejected or discarded.
    pub fn named(name: &str) -> Option<Self> {
        Some(Self {
            ty: explicit_spec(name)?.name,
            params: BTreeMap::new(),
        })
    }
    pub fn output_name(&self, name: &str) -> Option<&'static str> {
        Some(explicit_spec(self.ty)?.output(name)?.name)
    }
    pub fn input_name(&self, name: &str) -> Option<&'static str> {
        Some(
            explicit_spec(self.ty)?
                .inputs
                .iter()
                .find(|s| s.name == name)?
                .name,
        )
    }
    /// Resolve and check a constant, including string-valued enum labels.
    pub fn constant(&self, name: &str, mut value: Value) -> Option<(&'static str, Value)> {
        let input = explicit_spec(self.ty)?
            .inputs
            .iter()
            .find(|s| s.name == name)?;
        if let Value::Str(label) = &value
            && input.ty == Ty::Enum
            && input.enums.contains(&label.as_str())
        {
            value = Value::Enum(label.clone());
        }
        let tag = match &value {
            Value::Bool(_) => 1,
            Value::I32(_) => 2,
            Value::U32(_) => 3,
            Value::F32(_) => 4,
            Value::F2(_) => 5,
            Value::F3(_) => 6,
            Value::Enum(v) if input.enums.contains(&v.as_str()) => 7,
            Value::Str(_) => 8,
            Value::Affine(_) => 9,
            Value::Asset(_) => 10,
            Value::Array(_) => 11,
            Value::U64(_) => 12,
            _ => return None,
        };
        (input.ty.tag() == Some(tag)).then_some((input.name, value))
    }

    pub fn input_kind(&self, name: &str) -> Option<LinkKind> {
        explicit_spec(self.ty)?
            .inputs
            .iter()
            .find(|s| s.name == name && s.linkable)?
            .ty
            .link_kind()
    }

    pub fn output_kind(&self, name: &str) -> Option<LinkKind> {
        explicit_spec(self.ty)?.output(name)?.ty.link_kind()
    }

    pub fn input_names(&self) -> Vec<&'static str> {
        explicit_spec(self.ty)
            .map(|spec| spec.inputs.iter().map(|s| s.name).collect())
            .unwrap_or_default()
    }

    pub fn linkable_input_names(&self) -> Vec<&'static str> {
        explicit_spec(self.ty)
            .map(|spec| {
                spec.inputs
                    .iter()
                    .filter(|s| s.linkable)
                    .map(|s| s.name)
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn output_names(&self) -> Vec<&'static str> {
        explicit_spec(self.ty)
            .map(|spec| spec.outputs.iter().map(|s| s.name).collect())
            .unwrap_or_default()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub src: u32,
    pub out: &'static str,
    pub dst: u32,
    pub inlet: &'static str,
}

/// Canonical material shader graph builder and encoder.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialGraph {
    pub nodes: BTreeMap<u32, Node>,
    pub links: Vec<Link>,
}

impl MaterialGraph {
    pub fn decode(graph: &[u8], strings: &[u8]) -> Result<Self, Error> {
        parse_graph(graph, strings).map(|(graph, _)| graph)
    }

    /// Build a single Principled BSDF material wired to the implicit output node.
    pub fn principled(color: [f32; 3]) -> Self {
        let mut params = BTreeMap::new();
        params.insert("base_color", Value::F3(color));
        params.insert("metallic", Value::F32(0.0));
        params.insert("roughness", Value::F32(0.5));
        params.insert("ior", Value::F32(1.5));
        params.insert("alpha", Value::F32(1.0));
        params.insert("emission_color", Value::F3([1.0; 3]));
        params.insert("emission_strength", Value::F32(0.0));
        params.insert("transmission", Value::F32(0.0));
        params.insert("coat", Value::F32(0.0));
        let mut nodes = BTreeMap::new();
        nodes.insert(
            1,
            Node {
                ty: "principled_bsdf",
                params,
            },
        );
        let links = vec![Link {
            src: 1,
            out: "BSDF",
            dst: 0,
            inlet: "surface",
        }];
        Self { nodes, links }
    }

    /// Encode into (kind 6 graph bytes, kind 14 strings bytes).
    pub fn encode(&self) -> Result<(Vec<u8>, Vec<u8>), Error> {
        let node_count = u32::try_from(self.nodes.len()).map_err(|_| Error::Size)?;
        let link_count = u32::try_from(self.links.len()).map_err(|_| Error::Size)?;

        let mut names = BTreeSet::new();
        for node in self.nodes.values() {
            names.insert(node.ty);
            for (&key, value) in &node.params {
                names.insert(key);
                if let Value::Str(label) | Value::Enum(label) = value {
                    names.insert(label.as_str());
                }
            }
        }
        for link in &self.links {
            names.extend([link.out, link.inlet]);
        }
        let names: Vec<_> = names.into_iter().map(str::to_owned).collect();
        let string_bytes = encode_strings(&names)?;
        let sid: BTreeMap<_, _> = names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), i as u32))
            .collect();
        let mut out = registry_hash().encode();
        slab_hash(14, 1, 1, string_bytes.len() as u64, &string_bytes).put(&mut out);
        node_count.put(&mut out);
        link_count.put(&mut out);
        crate::NULL.put(&mut out);
        for (&id, node) in &self.nodes {
            id.put(&mut out);
            sid[node.ty].put(&mut out);
            u32::try_from(node.params.len())
                .map_err(|_| Error::Size)?
                .put(&mut out);
            for (&socket, value) in &node.params {
                sid[socket].put(&mut out);
                let (tag, bytes): (u16, Vec<u8>) = match value {
                    Value::Bool(v) => (1, vec![u8::from(*v)]),
                    Value::I32(v) => (2, v.encode()),
                    Value::U32(v) => (3, v.encode()),
                    Value::F32(v) => (4, v.encode()),
                    Value::F2(v) => (5, v.encode()),
                    Value::F3(v) => (6, v.encode()),
                    Value::Enum(v) => (7, sid[v.as_str()].encode()),
                    Value::Str(v) => (8, sid[v.as_str()].encode()),
                    Value::Affine(v) => (9, v.encode()),
                    Value::Asset(h) => (10, h.encode()),
                    Value::Array(h) => (11, h.encode()),
                    Value::U64(v) => (12, v.encode()),
                };
                tag.put(&mut out);
                0u16.put(&mut out);
                (bytes.len() as u32).put(&mut out);
                out.extend(bytes);
            }
        }
        let mut links = self.links.clone();
        links.sort_unstable_by_key(|l| (l.dst, l.inlet));
        for l in links {
            [l.src, sid[l.out], l.dst, sid[l.inlet]].put(&mut out);
        }
        // Use the same reflected socket, type and DAG checks in both directions.
        validate(&out, &string_bytes)?;
        Ok((out, string_bytes))
    }
}

fn used_str<'a>(table: &[&'a str], sid: u32, used: &mut [bool]) -> Result<&'a str, Error> {
    let idx = sid as usize;
    if idx >= table.len() {
        return Err(Error::Invalid("string SID out of range"));
    }
    used[idx] = true;
    Ok(table[idx])
}

fn decode_param(
    input: &InputSpec,
    tag: u16,
    raw: &[u8],
    table: &[&str],
    used: &mut [bool],
    refs: &mut Vec<Resource>,
) -> Result<Value, Error> {
    let expected_tag = input
        .ty
        .tag()
        .ok_or(Error::Invalid("socket is not settable"))?;
    if tag != expected_tag {
        return Err(Error::Invalid("parameter tag mismatch"));
    }
    let expected_len = input
        .ty
        .size()
        .ok_or(Error::Invalid("parameter has no size"))?;
    if raw.len() != expected_len {
        return Err(Error::Invalid("parameter length mismatch"));
    }
    Ok(match input.ty {
        Ty::Bool => {
            crate::require(raw[0] <= 1, "invalid bool")?;
            Value::Bool(raw[0] == 1)
        }
        Ty::I32 => Value::I32(i32::decode(raw)?),
        Ty::U32 => Value::U32(u32::decode(raw)?),
        Ty::U64 => Value::U64(u64::decode(raw)?),
        Ty::F32 => Value::F32(f32::decode(raw)?),
        Ty::F2 => Value::F2(Codec::decode(raw)?),
        Ty::Color | Ty::Vector => Value::F3(Codec::decode(raw)?),
        Ty::Affine => Value::Affine(Codec::decode(raw)?),
        Ty::Enum | Ty::Str => {
            let label = used_str(table, u32::decode(raw)?, used)?;
            if input.ty == Ty::Enum {
                crate::require(input.enums.contains(&label), "unknown enum label")?;
                Value::Enum(label.into())
            } else {
                Value::Str(label.into())
            }
        }
        Ty::Asset | Ty::Array => {
            let hash = H::decode(raw)?;
            crate::require(hash != crate::NULL, "missing asset")?;
            if input.ty == Ty::Asset {
                refs.push(Resource::Image(hash));
                Value::Asset(hash)
            } else {
                refs.push(Resource::Ramp(hash));
                Value::Array(hash)
            }
        }
        Ty::Closure => return Err(Error::Invalid("closure socket is not settable")),
    })
}

fn node_index(id: u32, nodes: &[(u32, &'static NodeSpec)]) -> Option<usize> {
    if id == 0 {
        Some(0)
    } else {
        nodes
            .binary_search_by_key(&id, |&(node_id, _)| node_id)
            .ok()
            .map(|i| i + 1)
    }
}

/// Validate a kind-6 graph and its kind-14 string table, returning referenced
/// external payload hashes and stream roles.
pub fn validate(graph: &[u8], strings: &[u8]) -> Result<Vec<Resource>, Error> {
    parse_graph(graph, strings).map(|(_, resources)| resources)
}
fn parse_graph(graph: &[u8], strings: &[u8]) -> Result<(MaterialGraph, Vec<Resource>), Error> {
    let mut decoded = MaterialGraph {
        nodes: BTreeMap::new(),
        links: Vec::new(),
    };
    let table = parse_strings(strings)?;
    let mut r = graph;
    let registry = H::read(&mut r)?;
    if registry != registry_hash() {
        return Err(Error::Invalid("unknown shader registry"));
    }
    let strings_hash = H::read(&mut r)?;
    let expected_hash = slab_hash(14, 1, 1, strings.len() as u64, strings);
    if strings_hash != expected_hash {
        return Err(Error::Digest);
    }
    let node_count = u32::read(&mut r)?;
    let link_count = u32::read(&mut r)?;
    let options = H::read(&mut r)?;
    if !is_zero_h(&options) {
        return Err(Error::Invalid("unsupported shader options"));
    }

    let mut used = vec![false; table.len()];
    // Each node record is at least id, type SID and parameter count.
    let node_cap = (node_count as usize).min(r.len() / 12);
    let mut nodes: Vec<(u32, &'static NodeSpec)> = Vec::with_capacity(node_cap);
    let mut satisfied: Vec<Vec<bool>> = Vec::with_capacity(node_cap);
    let mut refs: Vec<Resource> = Vec::new();

    for _ in 0..node_count {
        let id = u32::read(&mut r)?;
        if id == 0 {
            return Err(Error::Invalid("node id 0 is reserved"));
        }
        if let Some(&(prev, _)) = nodes.last()
            && id <= prev
        {
            return Err(Error::Invalid("nodes not sorted unique"));
        }
        let type_sid = u32::read(&mut r)?;
        let type_name = used_str(&table, type_sid, &mut used)?;
        if type_name == OUTPUT_SPEC.name {
            return Err(Error::Invalid("output node is implicit"));
        }
        let spec = explicit_spec(type_name).ok_or(Error::Invalid("unknown node type"))?;
        let param_count = u32::read(&mut r)? as usize;
        if param_count > spec.inputs.len() {
            return Err(Error::Invalid("too many node parameters"));
        }
        let mut params = BTreeMap::new();
        let mut present = vec![false; spec.inputs.len()];
        let mut prev_sid: Option<u32> = None;
        for _ in 0..param_count {
            let socket_sid = u32::read(&mut r)?;
            if let Some(prev) = prev_sid
                && socket_sid <= prev
            {
                return Err(Error::Invalid("parameters not sorted unique"));
            }
            prev_sid = Some(socket_sid);
            let socket_name = used_str(&table, socket_sid, &mut used)?;
            let in_idx = spec
                .inputs
                .iter()
                .position(|s| s.name == socket_name)
                .ok_or(Error::Invalid("unknown input socket"))?;
            if present[in_idx] {
                return Err(Error::Invalid("duplicate parameter"));
            }
            present[in_idx] = true;
            let input = &spec.inputs[in_idx];
            let tag = u16::read(&mut r)?;
            let flags = u16::read(&mut r)?;
            if flags != 0 {
                return Err(Error::Invalid("nonzero parameter flags"));
            }
            let len = u32::read(&mut r)? as usize;
            let raw = take(&mut r, len)?;
            params.insert(
                input.name,
                decode_param(input, tag, raw, &table, &mut used, &mut refs)?,
            );
        }
        decoded.nodes.insert(
            id,
            Node {
                ty: spec.name,
                params,
            },
        );
        nodes.push((id, spec));
        satisfied.push(present);
    }

    // Each link record is four u32 fields.
    let mut links: Vec<(u32, u32)> = Vec::with_capacity((link_count as usize).min(r.len() / 16));
    let mut prev_key: Option<(u32, u32)> = None;
    let mut linked_output = false;
    for _ in 0..link_count {
        let src = u32::read(&mut r)?;
        let out_sid = u32::read(&mut r)?;
        let dst = u32::read(&mut r)?;
        let in_sid = u32::read(&mut r)?;
        let key = (dst, in_sid);
        if let Some(prev) = prev_key
            && key <= prev
        {
            return Err(Error::Invalid("links not sorted or duplicate input"));
        }
        prev_key = Some(key);
        let out_name = used_str(&table, out_sid, &mut used)?;
        let in_name = used_str(&table, in_sid, &mut used)?;
        let src_idx = nodes
            .binary_search_by_key(&src, |&(node_id, _)| node_id)
            .map_err(|_| Error::Invalid("link source missing"))?;
        let src_spec = nodes[src_idx].1;
        let output = src_spec
            .output(out_name)
            .ok_or(Error::Invalid("unknown output socket"))?;
        let (dst_spec, dst_idx) = if dst == 0 {
            (&OUTPUT_SPEC, None)
        } else {
            let idx = nodes
                .binary_search_by_key(&dst, |&(node_id, _)| node_id)
                .map_err(|_| Error::Invalid("link destination missing"))?;
            (nodes[idx].1, Some(idx))
        };
        let in_pos = dst_spec
            .inputs
            .iter()
            .position(|s| s.name == in_name)
            .ok_or(Error::Invalid("unknown input socket"))?;
        let input = &dst_spec.inputs[in_pos];
        let compatible = input.linkable
            && match (output.ty.link_kind(), input.ty.link_kind()) {
                // Cycles ShaderGraph::connect inserts numeric conversion nodes.
                // Keep closures separate and never coerce enum/property sockets.
                (Some(a), Some(b)) => (a == LinkKind::Closure) == (b == LinkKind::Closure),
                _ => false,
            };
        if !compatible {
            return Err(Error::Invalid("incompatible link"));
        }
        if let Some(idx) = dst_idx {
            crate::require(
                !satisfied[idx][in_pos],
                "linked socket already has a constant",
            )?;
            satisfied[idx][in_pos] = true;
        } else {
            linked_output = true;
        }
        decoded.links.push(Link {
            src,
            dst,
            out: output.name,
            inlet: input.name,
        });
        links.push((src, dst));
    }
    crate::require(r.is_empty(), "trailing shader bytes")?;

    if !linked_output {
        return Err(Error::Invalid("output is not connected"));
    }
    for (idx, (_, spec)) in nodes.iter().enumerate() {
        for (pos, input) in spec.inputs.iter().enumerate() {
            if input.required && !satisfied[idx][pos] {
                return Err(Error::Invalid("missing required input"));
            }
        }
    }
    if used.iter().any(|&flag| !flag) {
        return Err(Error::Invalid("unused string table entry"));
    }

    let total_nodes = nodes.len() + 1;
    let mut adjacency = vec![Vec::new(); total_nodes];
    let mut incoming = vec![Vec::new(); total_nodes];
    let mut indegree = vec![0u32; total_nodes];
    for &(src, dst) in &links {
        let s = node_index(src, &nodes).ok_or(Error::Invalid("link source missing"))?;
        let d = node_index(dst, &nodes).ok_or(Error::Invalid("link destination missing"))?;
        adjacency[s].push(d);
        incoming[d].push(s);
        indegree[d] = indegree[d].checked_add(1).ok_or(Error::Size)?;
    }
    let mut queue = VecDeque::new();
    for (idx, &degree) in indegree.iter().enumerate() {
        if degree == 0 {
            queue.push_back(idx);
        }
    }
    let mut depth = vec![0u32; total_nodes];
    let mut processed = 0usize;
    while let Some(u) = queue.pop_front() {
        processed += 1;
        let current = depth[u];
        for &v in &adjacency[u] {
            let next = current.checked_add(1).ok_or(Error::Size)?;
            if next > depth[v] {
                depth[v] = next;
            }
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if processed != total_nodes {
        return Err(Error::Depth);
    }

    let mut visited = vec![false; total_nodes];
    let mut stack = vec![0usize];
    visited[0] = true;
    let mut reached = 1usize;
    while let Some(u) = stack.pop() {
        for &prev in &incoming[u] {
            if !visited[prev] {
                visited[prev] = true;
                reached += 1;
                stack.push(prev);
            }
        }
    }
    if reached != total_nodes {
        return Err(Error::Invalid("orphan shader node"));
    }

    refs.sort_unstable();
    refs.dedup();
    Ok((decoded, refs))
}

#[cfg(test)]
mod tests {
    use super::*;

    type Params = Vec<(&'static str, Value)>;
    type Links = Vec<(u32, &'static str, u32, &'static str)>;

    fn build(nodes: Vec<(u32, &'static str, Params)>, links: Links) -> MaterialGraph {
        let nodes = nodes
            .into_iter()
            .map(|(id, ty, params)| {
                let params = params.into_iter().collect();
                (id, Node { ty, params })
            })
            .collect();
        let links = links
            .into_iter()
            .map(|(src, out, dst, inlet)| Link {
                src,
                out,
                dst,
                inlet,
            })
            .collect();
        MaterialGraph { nodes, links }
    }

    fn manual_strings(items: &[String]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(items.len() as u32).to_le_bytes());
        for text in items {
            out.extend_from_slice(&(text.len() as u32).to_le_bytes());
            out.extend_from_slice(text.as_bytes());
        }
        out
    }

    fn principled_bytes(color: [f32; 3]) -> (Vec<u8>, Vec<u8>) {
        match MaterialGraph::principled(color).encode() {
            Ok(pair) => pair,
            Err(_) => panic!("principled encode failed"),
        }
    }

    fn noise_node(scale: Option<f32>, dims: &'static str) -> Node {
        let mut params = BTreeMap::new();
        params.insert("detail", Value::F32(2.0));
        params.insert("dimensions", Value::Enum(dims.to_string()));
        if let Some(scale) = scale {
            params.insert("scale", Value::F32(scale));
        }
        Node {
            ty: "noise_texture",
            params,
        }
    }

    #[test]
    fn principled_roundtrip_is_canonical() {
        let (graph, strings) = principled_bytes([0.8, 0.25, 0.1]);
        assert!(validate_strings(&strings).is_ok());
        match validate(&graph, &strings) {
            Ok(refs) => assert!(refs.is_empty()),
            Err(_) => panic!("principled validation failed"),
        }
        let (again, again_strings) = principled_bytes([0.8, 0.25, 0.1]);
        assert_eq!(
            MaterialGraph::decode(&graph, &strings)
                .unwrap()
                .encode()
                .unwrap(),
            (again.clone(), again_strings.clone())
        );
        assert_eq!(graph, again);
        assert_eq!(strings, again_strings);
        assert_eq!(&graph[64..68], &1u32.to_le_bytes());
        assert_eq!(&graph[68..72], &1u32.to_le_bytes());
        assert_eq!(&graph[72..104], &[0u8; 32]);
    }

    #[test]
    fn floats_are_finite_and_normalized() {
        let (graph, strings) = principled_bytes([-0.0, 0.0, 1.0]);
        assert!(validate(&graph, &strings).is_ok());
        assert!(
            MaterialGraph::principled([f32::NAN, 0.0, 0.0])
                .encode()
                .is_err()
        );
        assert!(
            MaterialGraph::principled([0.0, f32::INFINITY, 0.0])
                .encode()
                .is_err()
        );
        assert!(
            MaterialGraph::principled([0.0, 0.0, f32::NEG_INFINITY])
                .encode()
                .is_err()
        );

        let (graph, strings) = principled_bytes([123.456, 0.5, 0.25]);
        let needle = 123.456f32.to_le_bytes();
        let pos = match graph.windows(4).position(|w| w == needle) {
            Some(pos) => pos,
            None => panic!("float payload missing"),
        };
        let mut neg_zero = graph.clone();
        neg_zero[pos..pos + 4].copy_from_slice(&(-0.0f32).to_le_bytes());
        assert!(validate(&neg_zero, &strings).is_err());
        let mut nan = graph;
        nan[pos..pos + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(validate(&nan, &strings).is_err());
    }

    #[test]
    fn strings_validation_rejects_adversarial_tables() {
        let empty = 0u32.to_le_bytes();
        assert!(validate_strings(&empty).is_ok());
        assert!(validate_strings(&[]).is_err());

        let unsorted: Vec<String> = vec!["b".to_string(), "a".to_string()];
        assert!(validate_strings(&manual_strings(&unsorted)).is_err());
        let duplicate: Vec<String> = vec!["a".to_string(), "a".to_string()];
        assert!(validate_strings(&manual_strings(&duplicate)).is_err());
        let blank: Vec<String> = vec![String::new()];
        assert!(validate_strings(&manual_strings(&blank)).is_err());
        let valid: Vec<String> = vec!["a".to_string(), "b".to_string()];
        let good = manual_strings(&valid);
        assert!(validate_strings(&good).is_ok());
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(validate_strings(&trailing).is_err());

        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(&1u32.to_le_bytes());
        bad_utf8.extend_from_slice(&1u32.to_le_bytes());
        bad_utf8.push(0xff);
        assert!(validate_strings(&bad_utf8).is_err());

        let mut huge_len = Vec::new();
        huge_len.extend_from_slice(&1u32.to_le_bytes());
        huge_len.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(validate_strings(&huge_len).is_err());

        let long: Vec<String> = vec!["a".repeat(1025)];
        assert!(validate_strings(&manual_strings(&long)).is_ok());
    }

    #[test]
    fn graph_validation_rejects_truncation_trailing_and_header_corruption() {
        let (graph, strings) = principled_bytes([0.7, 0.4, 0.2]);
        for cut in [
            0,
            1,
            31,
            32,
            63,
            64,
            67,
            68,
            71,
            72,
            103,
            104,
            graph.len() - 1,
        ] {
            assert!(validate(&graph[..cut], &strings).is_err());
        }
        let mut trailing = graph.clone();
        trailing.push(0);
        assert!(validate(&trailing, &strings).is_err());

        let mut bad_registry = graph.clone();
        bad_registry[0] ^= 1;
        assert!(validate(&bad_registry, &strings).is_err());
        let mut bad_strings_hash = graph.clone();
        bad_strings_hash[32] ^= 1;
        assert!(validate(&bad_strings_hash, &strings).is_err());
        let mut bad_options = graph.clone();
        bad_options[72] = 1;
        assert!(validate(&bad_options, &strings).is_err());
        let mut bad_node_id = graph.clone();
        bad_node_id[104..108].copy_from_slice(&0u32.to_le_bytes());
        assert!(validate(&bad_node_id, &strings).is_err());
        let mut bad_flags = graph.clone();
        bad_flags[122] = 1;
        assert!(validate(&bad_flags, &strings).is_err());
        let mut bad_len = graph;
        bad_len[124..128].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(validate(&bad_len, &strings).is_err());

        let mut bad_strings = strings;
        bad_strings.push(0);
        assert!(validate(&principled_bytes([0.1, 0.2, 0.3]).0, &bad_strings).is_err());
    }

    #[test]
    fn recipe_graph_reports_external_raw_streams() {
        let graph = build(
            vec![
                (
                    1,
                    "noise_texture",
                    vec![
                        ("detail", Value::F32(2.0)),
                        ("dimensions", Value::Enum("3D".to_string())),
                        ("scale", Value::F32(4.0)),
                    ],
                ),
                (2, "bump", vec![("strength", Value::F32(0.2))]),
                (
                    3,
                    "rgb_ramp",
                    vec![
                        ("color_ramp", Value::Array([9u8; 32])),
                        ("interpolate", Value::Bool(false)),
                    ],
                ),
                (
                    4,
                    "image_texture",
                    vec![
                        ("alpha_type", Value::Enum("auto".to_string())),
                        ("colorspace", Value::Str("sRGB".to_string())),
                        ("filename", Value::Asset([7u8; 32])),
                    ],
                ),
                (
                    5,
                    "principled_bsdf",
                    vec![
                        ("alpha", Value::F32(1.0)),
                        ("coat", Value::F32(0.0)),
                        ("emission_color", Value::F3([0.0; 3])),
                        ("emission_strength", Value::F32(0.0)),
                        ("ior", Value::F32(1.5)),
                        ("metallic", Value::F32(0.0)),
                        ("transmission", Value::F32(0.0)),
                    ],
                ),
            ],
            vec![
                (1, "fac", 2, "height"),
                (1, "fac", 3, "fac"),
                (2, "normal", 5, "normal"),
                (3, "color", 5, "base_color"),
                (4, "alpha", 5, "roughness"),
                (5, "BSDF", 0, "surface"),
            ],
        );
        let (bytes, strings) = match graph.encode() {
            Ok(pair) => pair,
            Err(_) => panic!("recipe encode failed"),
        };
        match validate(&bytes, &strings) {
            Ok(refs) => assert_eq!(
                refs,
                vec![Resource::Image([7; 32]), Resource::Ramp([9; 32])]
            ),
            Err(_) => panic!("recipe validation failed"),
        }
        match validate_strings(&strings) {
            Ok(()) => {}
            Err(_) => panic!("recipe strings invalid"),
        }
    }

    #[test]
    fn rejects_schema_link_cycle_and_depth_violations() {
        assert!(
            build(
                vec![(0, "principled_bsdf", vec![])],
                vec![(0, "BSDF", 0, "surface")],
            )
            .encode()
            .is_err()
        );
        assert!(
            build(
                vec![(1, "unknown_node", vec![])],
                vec![(1, "out", 0, "surface")],
            )
            .encode()
            .is_err()
        );

        let bad_enum = build(
            vec![(
                1,
                "noise_texture",
                vec![
                    ("detail", Value::F32(2.0)),
                    ("dimensions", Value::Enum("5D".to_string())),
                    ("scale", Value::F32(1.0)),
                ],
            )],
            vec![],
        );
        assert!(bad_enum.encode().is_err());

        let missing_required = build(
            vec![(
                1,
                "principled_bsdf",
                vec![("base_color", Value::F3([1.0; 3]))],
            )],
            vec![(1, "BSDF", 0, "surface")],
        );
        assert!(missing_required.encode().is_err());

        let zero_asset = build(
            vec![(
                1,
                "image_texture",
                vec![
                    ("alpha_type", Value::Enum("auto".to_string())),
                    ("colorspace", Value::Str("sRGB".to_string())),
                    ("filename", Value::Asset([0u8; 32])),
                ],
            )],
            vec![(1, "color", 2, "color")],
        );
        assert!(zero_asset.encode().is_err());

        let mut converted = build(
            vec![
                (
                    1,
                    "noise_texture",
                    vec![
                        ("detail", Value::F32(2.0)),
                        ("dimensions", Value::Enum("3D".to_string())),
                        ("scale", Value::F32(1.0)),
                    ],
                ),
                (
                    2,
                    "principled_bsdf",
                    vec![
                        ("alpha", Value::F32(1.0)),
                        ("coat", Value::F32(0.0)),
                        ("emission_color", Value::F3([0.0; 3])),
                        ("emission_strength", Value::F32(0.0)),
                        ("ior", Value::F32(1.5)),
                        ("metallic", Value::F32(0.0)),
                        ("roughness", Value::F32(0.5)),
                        ("transmission", Value::F32(0.0)),
                    ],
                ),
            ],
            vec![(1, "fac", 2, "base_color"), (2, "BSDF", 0, "surface")],
        );
        assert!(converted.encode().is_ok());
        // Thin Wall is an integer socket, unlike node settings whose
        // storage happens to use the same numeric types.
        converted.links.push(Link {
            src: 1,
            out: "fac",
            dst: 2,
            inlet: "thin_wall",
        });
        assert!(converted.encode().is_ok());
        converted.links.pop();
        converted.links[1].src = 1;
        converted.links[1].out = "fac";
        assert!(converted.encode().is_err());

        let property_link = build(
            vec![
                (1, "value", vec![]),
                (2, "color", vec![]),
                (3, "emission", vec![]),
            ],
            vec![
                (1, "value", 2, "value"),
                (2, "color", 3, "color"),
                (3, "emission", 0, "surface"),
            ],
        );
        assert!(matches!(
            property_link.encode(),
            Err(Error::Invalid("incompatible link"))
        ));

        let orphan = build(
            vec![
                (
                    1,
                    "principled_bsdf",
                    vec![
                        ("alpha", Value::F32(1.0)),
                        ("base_color", Value::F3([1.0; 3])),
                        ("coat", Value::F32(0.0)),
                        ("emission_color", Value::F3([0.0; 3])),
                        ("emission_strength", Value::F32(0.0)),
                        ("ior", Value::F32(1.5)),
                        ("metallic", Value::F32(0.0)),
                        ("roughness", Value::F32(0.5)),
                        ("transmission", Value::F32(0.0)),
                    ],
                ),
                (
                    2,
                    "noise_texture",
                    vec![
                        ("detail", Value::F32(2.0)),
                        ("dimensions", Value::Enum("3D".to_string())),
                        ("scale", Value::F32(1.0)),
                    ],
                ),
            ],
            vec![(1, "BSDF", 0, "surface")],
        );
        assert!(orphan.encode().is_err());

        let duplicate_input = build(
            vec![
                (
                    1,
                    "bump",
                    vec![("height", Value::F32(1.0)), ("strength", Value::F32(1.0))],
                ),
                (
                    2,
                    "principled_bsdf",
                    vec![
                        ("alpha", Value::F32(1.0)),
                        ("base_color", Value::F3([1.0; 3])),
                        ("coat", Value::F32(0.0)),
                        ("emission_color", Value::F3([0.0; 3])),
                        ("emission_strength", Value::F32(0.0)),
                        ("ior", Value::F32(1.5)),
                        ("metallic", Value::F32(0.0)),
                        ("roughness", Value::F32(0.5)),
                        ("transmission", Value::F32(0.0)),
                    ],
                ),
            ],
            vec![
                (1, "normal", 2, "normal"),
                (1, "normal", 2, "normal"),
                (2, "BSDF", 0, "surface"),
            ],
        );
        assert!(duplicate_input.encode().is_err());

        let cyclic = MaterialGraph {
            nodes: BTreeMap::from([
                (1, noise_node(None, "3D")),
                (2, noise_node(None, "3D")),
                (
                    3,
                    Node {
                        ty: "background_shader",
                        params: BTreeMap::from([("strength", Value::F32(1.0))]),
                    },
                ),
            ]),
            links: vec![
                Link {
                    src: 1,
                    out: "fac",
                    dst: 2,
                    inlet: "scale",
                },
                Link {
                    src: 2,
                    out: "fac",
                    dst: 1,
                    inlet: "scale",
                },
                Link {
                    src: 2,
                    out: "color",
                    dst: 3,
                    inlet: "color",
                },
                Link {
                    src: 3,
                    out: "background",
                    dst: 0,
                    inlet: "surface",
                },
            ],
        };
        assert!(matches!(cyclic.encode(), Err(Error::Depth)));

        let mut deep_nodes = BTreeMap::new();
        let mut deep_links = Vec::new();
        for id in 1..=66u32 {
            let scale = if id == 1 { Some(4.0) } else { None };
            deep_nodes.insert(id, noise_node(scale, "3D"));
            if id < 66 {
                deep_links.push(Link {
                    src: id,
                    out: "fac",
                    dst: id + 1,
                    inlet: "scale",
                });
            }
        }
        deep_nodes.insert(
            67,
            Node {
                ty: "background_shader",
                params: BTreeMap::from([("strength", Value::F32(1.0))]),
            },
        );
        deep_links.push(Link {
            src: 66,
            out: "color",
            dst: 67,
            inlet: "color",
        });
        deep_links.push(Link {
            src: 67,
            out: "background",
            dst: 0,
            inlet: "surface",
        });
        let too_deep = MaterialGraph {
            nodes: deep_nodes,
            links: deep_links,
        };
        assert!(too_deep.encode().is_ok());
    }

    #[test]
    fn rejects_unused_string_entries() {
        let (graph, strings) = principled_bytes([0.3, 0.6, 0.9]);
        let parsed = match parse_strings(&strings) {
            Ok(names) => names.into_iter().map(str::to_string).collect::<Vec<_>>(),
            Err(_) => panic!("strings parse failed"),
        };
        let mut names = parsed;
        names.push("zzzz".to_string());
        let extended = manual_strings(&names);
        let mut patched = graph;
        patched[32..64].copy_from_slice(&slab_hash(14, 1, 1, extended.len() as u64, &extended));
        assert!(validate_strings(&extended).is_ok());
        assert!(validate(&patched, &extended).is_err());
    }
}
