//! BSG1 material shader graph codec and strict validator client.

use std::collections::{BTreeMap, HashMap};
use std::sync::{LazyLock, OnceLock};

use crate::hook;
use crate::wire::{R, W};

use super::{
    decode_err, Error, H, OP_BSG_GRAPH_DECODE, OP_BSG_GRAPH_ENCODE, OP_BSG_GRAPH_PRINCIPLED,
    OP_BSG_SHADER_REGISTRY, OP_BSG_SHADER_VALIDATE,
    OP_BSG_SHADER_VALIDATE_STRINGS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Resource {
    Image(H),
    Ramp(H),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkKind {
    Integer,
    Float,
    Color,
    Vector,
    Closure,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShaderTy {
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

impl ShaderTy {
    fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Bool,
            2 => Self::I32,
            3 => Self::U32,
            4 => Self::F32,
            5 => Self::F2,
            6 => Self::Color,
            7 => Self::Vector,
            8 => Self::Closure,
            9 => Self::Enum,
            10 => Self::Str,
            11 => Self::Affine,
            12 => Self::Asset,
            13 => Self::Array,
            14 => Self::U64,
            _ => Self::F32,
        }
    }

    fn tag(self) -> Option<u16> {
        match self {
            Self::Bool => Some(1),
            Self::I32 => Some(2),
            Self::U32 => Some(3),
            Self::F32 => Some(4),
            Self::F2 => Some(5),
            Self::Color | Self::Vector => Some(6),
            Self::Enum => Some(7),
            Self::Str => Some(8),
            Self::Affine => Some(9),
            Self::Asset => Some(10),
            Self::Array => Some(11),
            Self::U64 => Some(12),
            Self::Closure => None,
        }
    }

    fn link_kind(self) -> Option<LinkKind> {
        match self {
            Self::F32 => Some(LinkKind::Float),
            Self::Color => Some(LinkKind::Color),
            Self::Vector => Some(LinkKind::Vector),
            Self::Closure => Some(LinkKind::Closure),
            Self::I32 => Some(LinkKind::Integer),
            _ => None,
        }
    }
}

#[allow(dead_code)]
struct InputSpec {
    name: String,
    ty: ShaderTy,
    required: bool,
    linkable: bool,
    enums: Vec<String>,
}

struct OutputSpec {
    name: String,
    ty: ShaderTy,
}

struct NodeSpec {
    name: String,
    inputs: Vec<InputSpec>,
    outputs: Vec<OutputSpec>,
}

struct Tables {
    registry: String,
    reflected: String,
    specs: Vec<NodeSpec>,
    by_name: HashMap<String, usize>,
}

fn parse_tables(out: &[u8]) -> Result<Tables, String> {
    let mut r = R::new(out);
    let registry = r.str()?;
    let reflected = r.str()?;
    let _hash = r.b32()?;
    let n = r.count(24)?;
    let mut specs = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.str()?;
        let ni = r.count(19)?;
        let mut inputs = Vec::with_capacity(ni);
        for _ in 0..ni {
            let iname = r.str()?;
            let code = r.u8()?;
            let required = r.bool()?;
            let linkable = r.bool()?;
            let ne = r.count(8)?;
            let mut enums = Vec::with_capacity(ne);
            for _ in 0..ne {
                enums.push(r.str()?);
            }
            inputs.push(InputSpec {
                name: iname,
                ty: ShaderTy::from_code(code),
                required,
                linkable,
                enums,
            });
        }
        let no = r.count(9)?;
        let mut outputs = Vec::with_capacity(no);
        for _ in 0..no {
            let oname = r.str()?;
            let code = r.u8()?;
            outputs.push(OutputSpec {
                name: oname,
                ty: ShaderTy::from_code(code),
            });
        }
        specs.push(NodeSpec {
            name,
            inputs,
            outputs,
        });
    }
    let mut by_name = HashMap::with_capacity(specs.len());
    for (i, spec) in specs.iter().enumerate() {
        by_name.insert(spec.name.clone(), i);
    }
    Ok(Tables {
        registry,
        reflected,
        specs,
        by_name,
    })
}

fn load_tables() -> Tables {
    let (rc, out) = hook::call(OP_BSG_SHADER_REGISTRY, &[], &[], &[]);
    if rc != 0 {
        panic!("BSG1 shader registry failed: {}", decode_err(rc, &out));
    }
    parse_tables(&out).unwrap_or_else(|e| panic!("BSG1 shader registry decode: {e}"))
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(load_tables)
}

pub static REGISTRY: LazyLock<&'static str> = LazyLock::new(|| tables().registry.as_str());
pub static REFLECTED_REGISTRY: LazyLock<&'static str> =
    LazyLock::new(|| tables().reflected.as_str());

fn names_map() -> &'static HashMap<String, &'static str> {
    static NAMES: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let t = tables();
        let mut map = HashMap::new();
        for spec in &t.specs {
            map.insert(spec.name.clone(), spec.name.as_str());
            for inp in &spec.inputs {
                map.insert(inp.name.clone(), inp.name.as_str());
            }
            for outp in &spec.outputs {
                map.insert(outp.name.clone(), outp.name.as_str());
            }
        }
        map.insert("surface".to_owned(), "surface");
        map.insert("volume".to_owned(), "volume");
        map.insert("displacement".to_owned(), "displacement");
        map
    })
}

fn intern_name(name: &str) -> Option<&'static str> {
    names_map().get(name).copied()
}

fn spec_for(ty: &str) -> Option<&'static NodeSpec> {
    let t = tables();
    let idx = *t.by_name.get(ty)?;
    Some(&t.specs[idx])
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
    pub fn named(name: &str) -> Option<Self> {
        let spec = spec_for(name)?;
        Some(Self {
            ty: spec.name.as_str(),
            params: BTreeMap::new(),
        })
    }

    pub fn output_name(&self, name: &str) -> Option<&'static str> {
        let spec = spec_for(self.ty)?;
        for out in &spec.outputs {
            if out.name == name {
                return Some(out.name.as_str());
            }
        }
        None
    }

    pub fn input_name(&self, name: &str) -> Option<&'static str> {
        let spec = spec_for(self.ty)?;
        for inp in &spec.inputs {
            if inp.name == name {
                return Some(inp.name.as_str());
            }
        }
        None
    }

    pub fn constant(&self, name: &str, mut value: Value) -> Option<(&'static str, Value)> {
        let spec = spec_for(self.ty)?;
        let mut found: Option<&'static InputSpec> = None;
        for inp in &spec.inputs {
            if inp.name == name {
                found = Some(inp);
                break;
            }
        }
        let input = found?;
        if let Value::Str(label) = &value
            && input.ty == ShaderTy::Enum
            && input.enums.iter().any(|e| e == label)
        {
            value = Value::Enum(label.clone());
        }
        let tag = match &value {
            Value::Bool(_) => 1u16,
            Value::I32(_) => 2u16,
            Value::U32(_) => 3u16,
            Value::F32(_) => 4u16,
            Value::F2(_) => 5u16,
            Value::F3(_) => 6u16,
            Value::Enum(v) if input.enums.iter().any(|e| e == v) => 7u16,
            Value::Str(_) => 8u16,
            Value::Affine(_) => 9u16,
            Value::Asset(_) => 10u16,
            Value::Array(_) => 11u16,
            Value::U64(_) => 12u16,
            _ => return None,
        };
        if input.ty.tag() == Some(tag) {
            Some((input.name.as_str(), value))
        } else {
            None
        }
    }

    pub fn input_kind(&self, name: &str) -> Option<LinkKind> {
        let spec = spec_for(self.ty)?;
        for inp in &spec.inputs {
            if inp.name == name && inp.linkable {
                return inp.ty.link_kind();
            }
        }
        None
    }

    pub fn output_kind(&self, name: &str) -> Option<LinkKind> {
        let spec = spec_for(self.ty)?;
        for out in &spec.outputs {
            if out.name == name {
                return out.ty.link_kind();
            }
        }
        None
    }

    pub fn input_names(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        if let Some(spec) = spec_for(self.ty) {
            for inp in &spec.inputs {
                out.push(inp.name.as_str());
            }
        }
        out
    }

    pub fn linkable_input_names(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        if let Some(spec) = spec_for(self.ty) {
            for inp in &spec.inputs {
                if inp.linkable {
                    out.push(inp.name.as_str());
                }
            }
        }
        out
    }

    pub fn output_names(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        if let Some(spec) = spec_for(self.ty) {
            for outp in &spec.outputs {
                out.push(outp.name.as_str());
            }
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub src: u32,
    pub out: &'static str,
    pub dst: u32,
    pub inlet: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MaterialGraph {
    pub nodes: BTreeMap<u32, Node>,
    pub links: Vec<Link>,
}

pub(crate) fn write_shader_value(w: &mut W, value: &Value) {
    match value {
        Value::Bool(v) => {
            w.u8(1);
            w.bool(*v);
        }
        Value::I32(v) => {
            w.u8(2);
            w.i32(*v);
        }
        Value::U32(v) => {
            w.u8(3);
            w.u32(*v);
        }
        Value::F32(v) => {
            w.u8(4);
            w.f32(*v);
        }
        Value::F2(v) => {
            w.u8(5);
            w.f32_2(*v);
        }
        Value::F3(v) => {
            w.u8(6);
            w.f32_3(*v);
        }
        Value::Enum(v) => {
            w.u8(7);
            w.str(v);
        }
        Value::Str(v) => {
            w.u8(8);
            w.str(v);
        }
        Value::Affine(v) => {
            w.u8(9);
            for x in v {
                w.f32(*x);
            }
        }
        Value::Asset(h) => {
            w.u8(10);
            w.b32(*h);
        }
        Value::Array(h) => {
            w.u8(11);
            w.b32(*h);
        }
        Value::U64(v) => {
            w.u8(12);
            w.u64(*v);
        }
    }
}

fn read_shader_value(r: &mut R<'_>) -> Result<Value, String> {
    let tag = r.u8()?;
    match tag {
        1 => Ok(Value::Bool(r.bool()?)),
        2 => Ok(Value::I32(r.i32()?)),
        3 => Ok(Value::U32(r.u32()?)),
        4 => Ok(Value::F32(r.f32()?)),
        5 => Ok(Value::F2(r.f32_2()?)),
        6 => Ok(Value::F3(r.f32_3()?)),
        7 => Ok(Value::Enum(r.str()?)),
        8 => Ok(Value::Str(r.str()?)),
        9 => {
            let mut out = [0f32; 12];
            for v in &mut out {
                *v = r.f32()?;
            }
            Ok(Value::Affine(out))
        }
        10 => Ok(Value::Asset(r.b32()?)),
        11 => Ok(Value::Array(r.b32()?)),
        12 => Ok(Value::U64(r.u64()?)),
        _ => Err(format!("unknown shader value tag {tag}")),
    }
}

pub(crate) fn write_graph(w: &mut W, g: &MaterialGraph) {
    w.u64(g.nodes.len() as u64);
    for (&id, node) in &g.nodes {
        w.u32(id);
        w.str(node.ty);
        w.u64(node.params.len() as u64);
        for (&key, value) in &node.params {
            w.str(key);
            write_shader_value(w, value);
        }
    }
    w.u64(g.links.len() as u64);
    for l in &g.links {
        w.u32(l.src);
        w.str(l.out);
        w.u32(l.dst);
        w.str(l.inlet);
    }
}

pub(crate) fn read_graph(r: &mut R<'_>) -> Result<MaterialGraph, String> {
    let nn = r.count(12)?;
    let mut nodes = BTreeMap::new();
    for _ in 0..nn {
        let id = r.u32()?;
        let ty_name = r.str()?;
        let ty = intern_name(&ty_name)
            .ok_or_else(|| format!("unknown shader node type {ty_name}"))?;
        let np = r.count(9)?;
        let mut params = BTreeMap::new();
        for _ in 0..np {
            let key_name = r.str()?;
            let key = intern_name(&key_name)
                .ok_or_else(|| format!("unknown shader socket {key_name}"))?;
            let value = read_shader_value(r)?;
            params.insert(key, value);
        }
        nodes.insert(id, Node { ty, params });
    }
    let nl = r.count(24)?;
    let mut links = Vec::with_capacity(nl);
    for _ in 0..nl {
        let src = r.u32()?;
        let out_name = r.str()?;
        let out = intern_name(&out_name)
            .ok_or_else(|| format!("unknown shader output {out_name}"))?;
        let dst = r.u32()?;
        let inlet_name = r.str()?;
        let inlet = intern_name(&inlet_name)
            .ok_or_else(|| format!("unknown shader inlet {inlet_name}"))?;
        links.push(Link {
            src,
            out,
            dst,
            inlet,
        });
    }
    Ok(MaterialGraph { nodes, links })
}

fn to_err(err: String) -> Error {
    Error::Invalid(err)
}

impl MaterialGraph {
    pub fn decode(graph: &[u8], strings: &[u8]) -> Result<Self, Error> {
        let mut w = W::new();
        w.bytes(graph);
        w.bytes(strings);
        let (rc, out) = hook::call(OP_BSG_GRAPH_DECODE, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        read_graph(&mut r).map_err(to_err)
    }

    pub fn principled(color: [f32; 3]) -> Self {
        let mut w = W::new();
        w.f32_3(color);
        let (rc, out) = hook::call(OP_BSG_GRAPH_PRINCIPLED, &w.buf, &[], &[]);
        if rc != 0 {
            panic!("BSG1 principled failed: {}", decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        read_graph(&mut r).unwrap_or_else(|e| panic!("BSG1 principled decode: {e}"))
    }

    pub fn encode(&self) -> Result<(Vec<u8>, Vec<u8>), Error> {
        let mut w = W::new();
        write_graph(&mut w, self);
        let (rc, out) = hook::call(OP_BSG_GRAPH_ENCODE, &w.buf, &[], &[]);
        if rc != 0 {
            return Err(decode_err(rc, &out));
        }
        let mut r = R::new(&out);
        let graph = r.bytes().map_err(to_err)?;
        let strings = r.bytes().map_err(to_err)?;
        Ok((graph, strings))
    }
}

pub fn validate_strings(bytes: &[u8]) -> Result<(), Error> {
    let mut w = W::new();
    w.bytes(bytes);
    let (rc, out) = hook::call(OP_BSG_SHADER_VALIDATE_STRINGS, &w.buf, &[], &[]);
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    Ok(())
}

pub fn validate(graph: &[u8], strings: &[u8]) -> Result<Vec<Resource>, Error> {
    let mut w = W::new();
    w.bytes(graph);
    w.bytes(strings);
    let (rc, out) = hook::call(OP_BSG_SHADER_VALIDATE, &w.buf, &[], &[]);
    if rc != 0 {
        return Err(decode_err(rc, &out));
    }
    let mut r = R::new(&out);
    let n = r.count(33).map_err(to_err)?;
    let mut refs = Vec::with_capacity(n);
    for _ in 0..n {
        let tag = r.u8().map_err(to_err)?;
        let hash = r.b32().map_err(to_err)?;
        match tag {
            0 => refs.push(Resource::Image(hash)),
            1 => refs.push(Resource::Ramp(hash)),
            _ => return Err(Error::Invalid(format!("unknown shader resource tag {tag}"))),
        }
    }
    Ok(refs)
}

pub mod probe {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::{MaterialGraph, write_graph};
    use crate::hook;
    use crate::wire::{R, W};
    use crate::scene_graph::{H, OP_BSG_PROBE, decode_err};

    #[derive(Clone, Copy, PartialEq)]
    pub enum Ray {
        Camera,
        Shadow(f32),
    }

    #[derive(Clone, Copy)]
    pub struct Probe<'a> {
        pub graph: &'a MaterialGraph,
        pub attribute: &'a dyn Fn(&str) -> Option<[f32; 4]>,
        pub ramp: &'a dyn Fn(&H) -> Option<Vec<u8>>,
        pub position: [f32; 3],
        pub normal: [f32; 3],
        pub view_distance: f32,
        pub ray: Ray,
    }

    struct AttrCtx<'a> {
        f: &'a dyn Fn(&str) -> Option<[f32; 4]>,
    }

    struct RampCtx<'a> {
        f: &'a dyn Fn(&H) -> Option<Vec<u8>>,
    }

    unsafe extern "C" fn attr_cb(
        cb_ctx: u64,
        _kind: u32,
        in_ptr: *const u8,
        in_len: usize,
        out_fn: hook::WriteOutFn,
        out_ctx: u64,
    ) -> i32 {
        if cb_ctx == 0 || (in_len != 0 && in_ptr.is_null()) {
            return 1;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let ctx = unsafe { &*(cb_ctx as usize as *const AttrCtx<'_>) };
            let bytes: &[u8] = if in_len == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(in_ptr, in_len) }
            };
            let Ok(name) = std::str::from_utf8(bytes) else {
                return 1;
            };
            match (ctx.f)(name) {
                Some(v) => {
                    let mut buf = [0u8; 16];
                    for (i, x) in v.iter().enumerate() {
                        buf[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
                    }
                    unsafe {
                        out_fn(out_ctx, buf.as_ptr(), buf.len());
                    }
                    0
                }
                None => 1,
            }
        }));
        result.unwrap_or(1)
    }

    unsafe extern "C" fn ramp_cb(
        cb_ctx: u64,
        _kind: u32,
        in_ptr: *const u8,
        in_len: usize,
        out_fn: hook::WriteOutFn,
        out_ctx: u64,
    ) -> i32 {
        if cb_ctx == 0 || in_ptr.is_null() || in_len != 32 {
            return 1;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let ctx = unsafe { &*(cb_ctx as usize as *const RampCtx<'_>) };
            let mut h = [0u8; 32];
            unsafe {
                std::ptr::copy_nonoverlapping(in_ptr, h.as_mut_ptr(), 32);
            }
            match (ctx.f)(&h) {
                Some(bytes) => {
                    if !bytes.is_empty() {
                        unsafe {
                            out_fn(out_ctx, bytes.as_ptr(), bytes.len());
                        }
                    }
                    0
                }
                None => 1,
            }
        }));
        result.unwrap_or(1)
    }

    impl Probe<'_> {
        fn call_probe(&self, qkind: u8, node: u32, name: &str) -> (i32, Vec<u8>) {
            let attr_ctx = AttrCtx { f: self.attribute };
            let ramp_ctx = RampCtx { f: self.ramp };
            let mut w = W::new();
            write_graph(&mut w, self.graph);
            let attr_f: unsafe extern "C" fn(u64, u32, *const u8, usize, hook::WriteOutFn, u64) -> i32 =
                attr_cb;
            let ramp_f: unsafe extern "C" fn(u64, u32, *const u8, usize, hook::WriteOutFn, u64) -> i32 =
                ramp_cb;
            w.u64(attr_f as usize as u64);
            w.u64(&attr_ctx as *const AttrCtx<'_> as usize as u64);
            w.u64(ramp_f as usize as u64);
            w.u64(&ramp_ctx as *const RampCtx<'_> as usize as u64);
            w.f32_3(self.position);
            w.f32_3(self.normal);
            w.f32(self.view_distance);
            match self.ray {
                Ray::Camera => w.u8(0),
                Ray::Shadow(d) => {
                    w.u8(1);
                    w.f32(d);
                }
            }
            w.u8(qkind);
            w.u32(node);
            w.str(name);
            let res = hook::call(OP_BSG_PROBE, &w.buf, &[], &[]);
            std::hint::black_box((&attr_ctx, &ramp_ctx));
            res
        }

        pub fn input(&self, node: u32, inlet: &str) -> Option<[f32; 4]> {
            let (rc, out) = self.call_probe(0, node, inlet);
            if rc != 0 {
                panic!("BSG1 probe input: {}", decode_err(rc, &out));
            }
            let mut r = R::new(&out);
            let found = r.u8().ok()?;
            if found == 0 {
                None
            } else if found == 1 {
                Some(r.f32_4().ok()?)
            } else {
                None
            }
        }

        pub fn output(&self, id: u32, out_name: &str) -> [f32; 4] {
            let (rc, out) = self.call_probe(1, id, out_name);
            if rc != 0 {
                panic!("BSG1 probe output: {}", decode_err(rc, &out));
            }
            let mut r = R::new(&out);
            r.f32_4().unwrap_or_else(|e| panic!("BSG1 probe output decode: {e}"))
        }
    }

}