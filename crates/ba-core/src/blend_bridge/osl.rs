//! Blender 5.3 `ShaderNodeScript` (OSL) parser, native SVM lowerer, and
//! `BAOSL001` Cycles OSL runtime transport.
//!
//! Dual-path execution:
//! 1. **Native GPU+CPU SVM lowering:** Pure procedural OSL shaders (math,
//!    vectors, `mix`/`clamp`/`smoothstep`, `noise`/`snoise`/`cellnoise`/
//!    `pnoise`, globals `P`/`N`/`Ng`/`I`/`u`/`v`, `if`/`else`, constant-bound
//!    `for` loops, helper functions, and standard closures) compile directly
//!    into native BSG1 Cycles shader nodes so they run on OptiX, CUDA, Metal,
//!    and CPU SVM at full speed.
//! 2. **Full Cycles OSL runtime (`BAOSL001`):** Precompiled `.oso` bytecode
//!    and `.osl` shaders using features outside the pure SVM subset (such as
//!    `trace`, `getattribute`, `texture`, derivatives, `matrix`, or dynamic
//!    loops) are packed into a content-addressed `BAOSL001` asset with
//!    type-safe adapter chains so `ba-cycles-worker` compiles and executes
//!    them through Cycles' `OSLManager` / `OSLShaderManager` when built with
//!    `WITH_CYCLES_OSL`.

use ba_data_abi::blend::{
    Blend,
    material::{Node as BlenderNode, SOCK_FLOAT, SOCK_RGBA, SOCK_VECTOR, Socket, SocketValue},
};
use ba_data_abi::scene_graph::{
    H, MaterialGraph,
    shader::{Link, LinkKind, Node, Value},
    wire,
};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
};

const SOCK_SHADER: i32 = 3;
const SOCK_INT: i32 = 6;
const SOCK_STRING: i32 = 7;

const NODE_SCRIPT_INTERNAL: i64 = 0;
const NODE_SCRIPT_EXTERNAL: i64 = 1;

/// Magic header for serialized Cycles OSL script assets in BSG1.
pub const BAOSL_MAGIC: &[u8; 8] = b"BAOSL001";

/// Parsed OSL parameter/value type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OslType {
    Float,
    Int,
    Color,
    Point,
    Vector,
    Normal,
    String,
    Closure,
    Matrix,
    Void,
}

impl OslType {
    fn is_vec3(self) -> bool {
        matches!(
            self,
            Self::Color | Self::Point | Self::Vector | Self::Normal
        )
    }

    fn wire_tag(self) -> u32 {
        match self {
            Self::Float => 0,
            Self::Int => 1,
            Self::Color => 2,
            Self::Vector => 3,
            Self::Point => 4,
            Self::Normal => 5,
            Self::String => 6,
            Self::Closure => 7,
            Self::Matrix | Self::Void => 0,
        }
    }

    fn from_socket_type(code: i32) -> Option<Self> {
        match code {
            SOCK_FLOAT => Some(Self::Float),
            SOCK_INT => Some(Self::Int),
            SOCK_RGBA => Some(Self::Color),
            SOCK_VECTOR => Some(Self::Vector),
            SOCK_STRING => Some(Self::String),
            SOCK_SHADER => Some(Self::Closure),
            _ => None,
        }
    }
}

/// Default value extracted from an OSL parameter declaration.
#[derive(Clone, Debug, PartialEq)]
pub enum OslDefault {
    Float(f32),
    Int(i32),
    Vec3([f32; 3]),
    String(String),
    Global(String),
    None,
}

/// One declared parameter (input or output) of an OSL shader.
#[derive(Clone, Debug)]
pub struct OslParam {
    pub name: String,
    pub ty: OslType,
    pub is_output: bool,
    pub default: OslDefault,
    default_expr: Option<Expr>,
}

/// Parsed OSL shader unit (optional helper functions + main shader).
#[derive(Clone, Debug)]
pub struct OslShader {
    pub kind: String,
    pub name: String,
    pub params: Vec<OslParam>,
    helpers: HashMap<String, OslFunc>,
    body: Vec<Stmt>,
    has_unknown_include: bool,
}

#[derive(Clone, Debug)]
struct OslFunc {
    ret: OslType,
    params: Vec<(OslType, String, bool)>,
    body: Vec<Stmt>,
}

/// Source payload loaded from a Blender `ShaderNodeScript`.
#[derive(Clone, Debug)]
pub enum ScriptSource {
    /// Embedded or external `.osl` source text (with optional original path).
    Osl {
        name: String,
        filepath: String,
        source: String,
        bytecode_hash: String,
        bytecode: String,
    },
    /// Precompiled `.oso` bytecode (embedded or read from disk).
    Oso {
        name: String,
        filepath: String,
        bytecode_hash: String,
        bytecode: String,
    },
    /// External path that could not be read locally (forwarded to worker).
    ExternalPath { name: String, filepath: String },
}

/// Which execution path lowered a `ShaderNodeScript`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LowerPath {
    /// Compiled directly into native BSG1 Cycles SVM nodes.
    Svm,
    /// Packed as a `BAOSL001` asset for Cycles' OSL runtime.
    OslRuntime,
}

/// Result of inserting a `ShaderNodeScript` into a `MaterialGraph`.
pub struct LoweredScript {
    pub path: LowerPath,
    /// Map from Blender output socket name/identifier to `(node_id, out_socket)`.
    pub outputs: HashMap<String, (u32, &'static str)>,
    /// For each linked Blender input socket (by `socket.old`), the list of
    /// `(dst_node_id, inlet_key, expected_kind)` sinks to connect upstream.
    pub input_sinks: Vec<(u64, u32, &'static str, LinkKind)>,
    /// Optional `BAOSL001` asset to stage into the scene.
    pub asset: Option<(H, Vec<u8>)>,
}

/// Read the `NodeShaderScript` source (internal `Text` block or external
/// `.osl`/`.oso` file) from a `.blend` document.
pub fn load_script_source(
    file: &Blend<'_>,
    node: &BlenderNode,
    base: &Path,
) -> Option<ScriptSource> {
    let storage = file.get(node.old)?.follow("storage")?;
    let mode = storage.int("mode");
    let bytecode_hash = storage.string("bytecode_hash").to_owned();
    let bytecode = read_c_string_ptr(storage, "bytecode").unwrap_or_default();
    let name = if node.name.is_empty() {
        "script".to_owned()
    } else {
        node.name.clone()
    };
    match mode {
        NODE_SCRIPT_INTERNAL => {
            let mut bytes = Vec::new();
            let mut text_name = name;
            if let Some(text) = file.get(node.id).filter(|t| t.ty() == "Text") {
                if !text.id_name().is_empty() {
                    text_name = text.id_name().to_owned();
                }
                for line in text.list("lines") {
                    let len = usize::try_from(line.int("len")).unwrap_or(0);
                    if len > 0
                        && let Some(raw) = line.data("line").and_then(|d| d.get(..len))
                    {
                        bytes.extend_from_slice(raw);
                    }
                    bytes.push(b'\n');
                }
            }
            let source = String::from_utf8_lossy(&bytes).into_owned();
            if !source.trim().is_empty() {
                Some(ScriptSource::Osl {
                    name: text_name,
                    filepath: String::new(),
                    source,
                    bytecode_hash,
                    bytecode,
                })
            } else if !bytecode.is_empty() {
                Some(ScriptSource::Oso {
                    name: text_name,
                    filepath: String::new(),
                    bytecode_hash,
                    bytecode,
                })
            } else {
                None
            }
        }
        NODE_SCRIPT_EXTERNAL => {
            let raw = storage.string("filepath");
            if raw.is_empty() {
                if !bytecode.is_empty() {
                    return Some(ScriptSource::Oso {
                        name,
                        filepath: String::new(),
                        bytecode_hash,
                        bytecode,
                    });
                }
                return None;
            }
            let resolved = resolve_blend_path(raw, base);
            let path_str = resolved.to_string_lossy().into_owned();
            let is_oso = resolved
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("oso"));
            if let Ok(bytes) = std::fs::read(&resolved) {
                let text = String::from_utf8_lossy(&bytes).into_owned();
                if is_oso {
                    let hash = if bytecode_hash.is_empty() {
                        blake3::hash(&bytes).to_hex().to_string()
                    } else {
                        bytecode_hash
                    };
                    Some(ScriptSource::Oso {
                        name,
                        filepath: path_str,
                        bytecode_hash: hash,
                        bytecode: text,
                    })
                } else {
                    Some(ScriptSource::Osl {
                        name,
                        filepath: path_str,
                        source: text,
                        bytecode_hash,
                        bytecode,
                    })
                }
            } else if !bytecode.is_empty() {
                Some(ScriptSource::Oso {
                    name,
                    filepath: path_str,
                    bytecode_hash,
                    bytecode,
                })
            } else {
                Some(ScriptSource::ExternalPath {
                    name,
                    filepath: path_str,
                })
            }
        }
        _ => None,
    }
}

fn read_c_string_ptr(owner: ba_data_abi::blend::Value<'_>, field: &str) -> Option<String> {
    if owner.ptr(field) == 0 {
        return None;
    }
    let raw = owner.data(field)?;
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let s = std::str::from_utf8(&raw[..end]).ok()?;
    (!s.is_empty()).then(|| s.to_owned())
}

fn resolve_blend_path(raw: &str, base: &Path) -> PathBuf {
    match raw.strip_prefix("//") {
        Some(rel) => base.join(rel),
        None => {
            let p = PathBuf::from(raw);
            if p.is_relative() { base.join(p) } else { p }
        }
    }
}

/// Lower a `ShaderNodeScript` into `graph`, preferring native SVM lowering and
/// falling back to `BAOSL001` when the shader needs the Cycles OSL runtime (or
/// when `force_osl_runtime` is true).
pub fn lower_script_node(
    file: &Blend<'_>,
    node: &BlenderNode,
    base: &Path,
    linked_inputs: &HashSet<u64>,
    graph: &mut MaterialGraph,
    next_id: &mut u32,
    force_osl_runtime: bool,
) -> Option<LoweredScript> {
    let source = load_script_source(file, node, base)?;
    lower_script_source(
        &source,
        node,
        linked_inputs,
        graph,
        next_id,
        force_osl_runtime,
    )
}

/// Lower an already-loaded [`ScriptSource`] into `graph`.
pub fn lower_script_source(
    source: &ScriptSource,
    node: &BlenderNode,
    linked_inputs: &HashSet<u64>,
    graph: &mut MaterialGraph,
    next_id: &mut u32,
    force_osl_runtime: bool,
) -> Option<LoweredScript> {
    let parsed = match source {
        ScriptSource::Osl { source: text, .. } => parse_osl(text).ok(),
        _ => None,
    };
    if !force_osl_runtime
        && let Some(shader) = &parsed
        && !shader.has_unknown_include
    {
        // Try SVM lowering on a scratch node/link buffer so a fallback leaves
        // `graph` untouched.
        let mut scratch_nodes = BTreeMap::new();
        let mut scratch_links = Vec::new();
        let mut scratch_id = *next_id;
        if let Ok(lowered) = lower_to_svm(
            shader,
            &node.inputs,
            &node.outputs,
            linked_inputs,
            &mut scratch_nodes,
            &mut scratch_links,
            &mut scratch_id,
        ) {
            graph.nodes.extend(scratch_nodes);
            graph.links.extend(scratch_links);
            *next_id = scratch_id;
            return Some(lowered);
        }
    }
    lower_to_osl_runtime(source, parsed.as_ref(), node, linked_inputs, graph, next_id)
}

/// Remove nodes unreachable from output node `0` and renumber surviving node
/// IDs contiguously `1..=N`.
pub fn prune_and_compact(graph: &mut MaterialGraph) {
    let mut by_dst: HashMap<u32, Vec<u32>> = HashMap::new();
    for link in &graph.links {
        by_dst.entry(link.dst).or_default().push(link.src);
    }
    let mut reachable = HashSet::new();
    let mut queue = VecDeque::new();
    queue.push_back(0u32);
    while let Some(id) = queue.pop_front() {
        if let Some(srcs) = by_dst.get(&id) {
            for &src in srcs {
                if src != 0 && reachable.insert(src) {
                    queue.push_back(src);
                }
            }
        }
    }
    let mut remap = HashMap::with_capacity(reachable.len() + 1);
    remap.insert(0u32, 0u32);
    let mut new_nodes = BTreeMap::new();
    let mut new_id = 1u32;
    let old_nodes = std::mem::take(&mut graph.nodes);
    for (old_id, node) in old_nodes {
        if reachable.contains(&old_id) {
            remap.insert(old_id, new_id);
            new_nodes.insert(new_id, node);
            new_id += 1;
        }
    }
    let old_links = std::mem::take(&mut graph.links);
    let mut new_links = Vec::with_capacity(old_links.len());
    for link in old_links {
        if let (Some(&src), Some(&dst)) = (remap.get(&link.src), remap.get(&link.dst)) {
            new_links.push(Link {
                src,
                out: link.out,
                dst,
                inlet: link.inlet,
            });
        }
    }
    graph.nodes = new_nodes;
    graph.links = new_links;
}

// ---------------------------------------------------------------------------
// Path 2: BAOSL001 Cycles OSL runtime encoding

fn push_text(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    let v = if v.is_finite() {
        if v == 0.0 { 0.0 } else { v }
    } else {
        0.0
    };
    buf.extend_from_slice(&v.to_le_bytes());
}

fn lower_to_osl_runtime(
    source: &ScriptSource,
    parsed: Option<&OslShader>,
    node: &BlenderNode,
    linked_inputs: &HashSet<u64>,
    graph: &mut MaterialGraph,
    next_id: &mut u32,
) -> Option<LoweredScript> {
    let (kind, name, filepath, bytecode_hash, code): (u32, &str, &str, &str, &str) = match source {
        ScriptSource::Osl {
            name,
            filepath,
            source,
            bytecode_hash,
            bytecode,
        } => {
            if !bytecode.is_empty() && !bytecode_hash.is_empty() && source.trim().is_empty() {
                (1, name, filepath, bytecode_hash, bytecode)
            } else {
                (0, name, filepath, bytecode_hash, source)
            }
        }
        ScriptSource::Oso {
            name,
            filepath,
            bytecode_hash,
            bytecode,
        } => (1, name, filepath, bytecode_hash, bytecode),
        ScriptSource::ExternalPath { name, filepath } => (2, name, filepath, "", ""),
    };

    // Collect output descriptors from Blender node sockets (or parsed OSL if empty).
    let mut out_specs: Vec<(String, String, OslType)> = Vec::new();
    for s in &node.outputs {
        let ty = parsed
            .and_then(|sh| {
                sh.params
                    .iter()
                    .find(|p| p.is_output && (p.name == s.name || p.name == s.identifier))
                    .map(|p| p.ty)
            })
            .or_else(|| OslType::from_socket_type(s.type_code))
            .unwrap_or(OslType::Float);
        out_specs.push((s.name.clone(), s.identifier.clone(), ty));
    }
    if out_specs.is_empty()
        && let Some(sh) = parsed
    {
        for p in sh.params.iter().filter(|p| p.is_output) {
            out_specs.push((p.name.clone(), p.name.clone(), p.ty));
        }
    }
    if out_specs.is_empty() {
        return None;
    }

    // Partition linked inputs into numeric vs closure.
    let mut linked_numeric: Vec<(String, u64)> = Vec::new();
    let mut linked_closure: Vec<(String, u64)> = Vec::new();
    let mut unlinked_params: Vec<(String, OslType, &Socket)> = Vec::new();
    for s in &node.inputs {
        let ty = parsed
            .and_then(|sh| {
                sh.params
                    .iter()
                    .find(|p| !p.is_output && (p.name == s.name || p.name == s.identifier))
                    .map(|p| p.ty)
            })
            .or_else(|| OslType::from_socket_type(s.type_code));
        let Some(ty) = ty else { continue };
        let pname = if s.name.is_empty() {
            s.identifier.clone()
        } else {
            s.name.clone()
        };
        if linked_inputs.contains(&s.old) {
            if ty == OslType::Closure {
                linked_closure.push((pname, s.old));
            } else if ty != OslType::String {
                linked_numeric.push((pname, s.old));
            }
        } else if ty != OslType::Closure {
            // Skip parameters whose OSL default is a shading global (P, N, etc.)
            // when the Blender socket still carries its zero placeholder, so
            // Cycles keeps the shader's `= P` / `= N` initializer.
            let is_global_default = parsed.is_some_and(|sh| {
                sh.params.iter().any(|p| {
                    !p.is_output
                        && p.name == pname
                        && matches!(p.default, OslDefault::Global(_))
                        && matches!(
                            s.default,
                            SocketValue::Vector([0.0, 0.0, 0.0, _]) | SocketValue::None
                        )
                })
            });
            if !is_global_default {
                unlinked_params.push((pname, ty, s));
            }
        }
    }

    let mut payload = BAOSL_MAGIC.to_vec();
    payload.extend_from_slice(&kind.to_le_bytes());
    push_text(&mut payload, name);
    push_text(&mut payload, filepath);
    push_text(&mut payload, bytecode_hash);
    push_text(&mut payload, code);

    payload.extend_from_slice(&(unlinked_params.len() as u32).to_le_bytes());
    for (pname, ty, s) in &unlinked_params {
        push_text(&mut payload, pname);
        payload.extend_from_slice(&ty.wire_tag().to_le_bytes());
        match ty {
            OslType::Float => push_f32(&mut payload, s.float()),
            OslType::Int => {
                let v = match s.default {
                    SocketValue::Int(i) => i,
                    SocketValue::Bool(b) => i32::from(b),
                    SocketValue::Float(f) => f as i32,
                    _ => 0,
                };
                payload.extend_from_slice(&v.to_le_bytes());
            }
            OslType::Color | OslType::Vector | OslType::Point | OslType::Normal => {
                let v = s.vector();
                push_f32(&mut payload, v[0]);
                push_f32(&mut payload, v[1]);
                push_f32(&mut payload, v[2]);
            }
            OslType::String => {
                let text = match &s.default {
                    SocketValue::String(t) => t.as_str(),
                    _ => "",
                };
                push_text(&mut payload, text);
            }
            _ => push_f32(&mut payload, 0.0),
        }
    }

    payload.extend_from_slice(&(linked_numeric.len() as u32).to_le_bytes());
    for (pname, _) in &linked_numeric {
        push_text(&mut payload, pname);
    }
    payload.extend_from_slice(&(linked_closure.len() as u32).to_le_bytes());
    for (pname, _) in &linked_closure {
        push_text(&mut payload, pname);
    }
    payload.extend_from_slice(&(out_specs.len() as u32).to_le_bytes());
    for (oname, _, ty) in &out_specs {
        push_text(&mut payload, oname);
        payload.extend_from_slice(&ty.wire_tag().to_le_bytes());
    }

    let hash = wire::slab_hash(13, 1, 1, payload.len() as u64, &payload);
    let mut alloc = |nodes: &mut BTreeMap<u32, Node>, n: Node| -> u32 {
        let id = *next_id;
        *next_id += 1;
        nodes.insert(id, n);
        id
    };

    let marker = alloc(
        &mut graph.nodes,
        Node {
            ty: "environment_texture",
            params: BTreeMap::from([
                ("filename", Value::Asset(hash)),
                ("colorspace", Value::Str("Linear Rec.709".into())),
                ("alpha_type", Value::Enum("auto".into())),
            ]),
        },
    );

    let mut input_sinks = Vec::new();
    // Chain linked numeric inputs into marker.vector via mix_color nodes.
    let mut prev_dst = (marker, "vector");
    for (k, (_, sock_old)) in linked_numeric.iter().enumerate() {
        let cid = alloc(
            &mut graph.nodes,
            Node {
                ty: "mix_color",
                params: BTreeMap::from([
                    ("fac", Value::F32(k as f32)),
                    ("a", Value::F3([0.0; 3])),
                    ("b", Value::F3([0.0; 3])),
                ]),
            },
        );
        graph.links.push(Link {
            src: cid,
            out: "result",
            dst: prev_dst.0,
            inlet: prev_dst.1,
        });
        if let Some(prev_node) = graph.nodes.get_mut(&prev_dst.0) {
            prev_node.params.remove(prev_dst.1);
        }
        input_sinks.push((*sock_old, cid, "a", LinkKind::Color));
        prev_dst = (cid, "b");
    }

    // Create one typed output adapter per output socket.
    let mut outputs = HashMap::new();
    let mut attached_closures = false;
    for (m, (oname, oident, ty)) in out_specs.iter().enumerate() {
        let (out_id, out_key): (u32, &'static str) = match ty {
            OslType::Float | OslType::Int => {
                let aid = alloc(
                    &mut graph.nodes,
                    Node {
                        ty: "mix_float",
                        params: BTreeMap::from([
                            ("fac", Value::F32(m as f32)),
                            ("a", Value::F32(0.0)),
                        ]),
                    },
                );
                graph.links.push(Link {
                    src: marker,
                    out: "alpha",
                    dst: aid,
                    inlet: "b",
                });
                (aid, "result")
            }
            OslType::Closure => {
                let aid = alloc(
                    &mut graph.nodes,
                    Node {
                        ty: "emission",
                        params: BTreeMap::from([("strength", Value::F32(m as f32))]),
                    },
                );
                graph.links.push(Link {
                    src: marker,
                    out: "color",
                    dst: aid,
                    inlet: "color",
                });
                let mut cur = (aid, "emission");
                if !attached_closures && !linked_closure.is_empty() {
                    attached_closures = true;
                    for (j, (_, sock_old)) in linked_closure.iter().enumerate() {
                        let mcid = alloc(
                            &mut graph.nodes,
                            Node {
                                ty: "mix_closure",
                                params: BTreeMap::from([("fac", Value::F32(j as f32))]),
                            },
                        );
                        graph.links.push(Link {
                            src: cur.0,
                            out: cur.1,
                            dst: mcid,
                            inlet: "closure1",
                        });
                        input_sinks.push((*sock_old, mcid, "closure2", LinkKind::Closure));
                        cur = (mcid, "closure");
                    }
                }
                cur
            }
            _ => {
                let aid = alloc(
                    &mut graph.nodes,
                    Node {
                        ty: "mix_color",
                        params: BTreeMap::from([
                            ("fac", Value::F32(m as f32)),
                            ("a", Value::F3([0.0; 3])),
                        ]),
                    },
                );
                graph.links.push(Link {
                    src: marker,
                    out: "color",
                    dst: aid,
                    inlet: "b",
                });
                (aid, "result")
            }
        };
        outputs.insert(oname.clone(), (out_id, out_key));
        if oident != oname {
            outputs.insert(oident.clone(), (out_id, out_key));
        }
    }

    Some(LoweredScript {
        path: LowerPath::OslRuntime,
        outputs,
        input_sinks,
        asset: Some((hash, payload)),
    })
}

// ---------------------------------------------------------------------------
// OSL AST

#[derive(Clone, Debug)]
enum Stmt {
    Decl(OslType, Vec<(String, Option<Expr>)>),
    Assign {
        name: String,
        comp: Option<usize>,
        op: AssignOp,
        value: Expr,
    },
    If {
        cond: Expr,
        then_b: Vec<Stmt>,
        else_b: Vec<Stmt>,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        step: Option<Box<Stmt>>,
        body: Vec<Stmt>,
    },
    Return(Option<Expr>),
    Expr(Expr),
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug)]
enum Expr {
    Num(f32),
    Str(String),
    Ident(String),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    Construct(OslType, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Comp(Box<Expr>, usize),
}

// ---------------------------------------------------------------------------
// OSL Preprocessor & Lexer

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Eof,
    Num(f32, bool),
    Str(String),
    Ident(String),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    Question,
    Colon,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    Assign,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PlusPlus,
    MinusMinus,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Other,
}

fn preprocess(src: &str) -> (String, HashMap<String, String>, bool) {
    // Strip // and /* */ comments while preserving strings and newlines.
    let bytes = src.as_bytes();
    let mut clean = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            clean.push('"');
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                clean.push(c as char);
                i += 1;
                if c == b'\\' && i < bytes.len() {
                    clean.push(bytes[i] as char);
                    i += 1;
                } else if c == b'"' {
                    break;
                }
            }
        } else if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    clean.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            clean.push(' ');
        } else {
            clean.push(b as char);
            i += 1;
        }
    }

    let mut macros = HashMap::new();
    let mut unknown_include = false;
    let mut out = String::with_capacity(clean.len());
    for line in clean.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix('#') {
            let rest = rest.trim_start();
            if let Some(inc) = rest.strip_prefix("include") {
                let inc = inc
                    .trim()
                    .trim_matches(|c| c == '"' || c == '<' || c == '>');
                if !matches!(inc, "stdosl.h" | "stdcycles.h") {
                    unknown_include = true;
                }
            } else if let Some(def) = rest.strip_prefix("define") {
                let def = def.trim_start();
                let end = def
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(def.len());
                let name = &def[..end];
                let after = &def[end..];
                if !name.is_empty() && !after.starts_with('(') {
                    let val = after.trim();
                    if !val.is_empty() {
                        macros.insert(name.to_owned(), val.to_owned());
                    }
                } else if after.starts_with('(') {
                    unknown_include = true;
                }
            }
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    (out, macros, unknown_include)
}

fn lex_osl(src: &str, macros: &HashMap<String, String>) -> Vec<Tok> {
    let mut toks = Vec::new();
    lex_into(src, macros, 0, &mut toks);
    toks.push(Tok::Eof);
    toks
}

fn lex_into(src: &str, macros: &HashMap<String, String>, depth: usize, out: &mut Vec<Tok>) {
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let start = i;
            let mut is_float = false;
            while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if bytes.get(i) == Some(&b'.') {
                is_float = true;
                i += 1;
                while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                }
            }
            if matches!(bytes.get(i), Some(b'e' | b'E')) {
                is_float = true;
                i += 1;
                if matches!(bytes.get(i), Some(b'+' | b'-')) {
                    i += 1;
                }
                while bytes.get(i).is_some_and(u8::is_ascii_digit) {
                    i += 1;
                }
            }
            let text = &src[start..i];
            if matches!(bytes.get(i), Some(b'f' | b'F')) {
                is_float = true;
                i += 1;
            }
            let val = text.parse::<f32>().unwrap_or(0.0);
            out.push(Tok::Num(val, !is_float));
            continue;
        }
        if b == b'"' {
            i += 1;
            let mut s = String::new();
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    s.push(match bytes[i] {
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        c => c as char,
                    });
                } else {
                    s.push(bytes[i] as char);
                }
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
            out.push(Tok::Str(s));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while bytes
                .get(i)
                .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                i += 1;
            }
            let ident = &src[start..i];
            if depth < 8
                && let Some(exp) = macros.get(ident)
            {
                lex_into(exp, macros, depth + 1, out);
            } else {
                out.push(Tok::Ident(ident.to_owned()));
            }
            continue;
        }
        if let Some(&n) = bytes.get(i + 1) {
            let two = match (b, n) {
                (b'+', b'=') => Some(Tok::PlusEq),
                (b'-', b'=') => Some(Tok::MinusEq),
                (b'*', b'=') => Some(Tok::StarEq),
                (b'/', b'=') => Some(Tok::SlashEq),
                (b'+', b'+') => Some(Tok::PlusPlus),
                (b'-', b'-') => Some(Tok::MinusMinus),
                (b'=', b'=') => Some(Tok::Eq),
                (b'!', b'=') => Some(Tok::Ne),
                (b'<', b'=') => Some(Tok::Le),
                (b'>', b'=') => Some(Tok::Ge),
                (b'&', b'&') => Some(Tok::And),
                (b'|', b'|') => Some(Tok::Or),
                _ => None,
            };
            if let Some(t) = two {
                out.push(t);
                i += 2;
                continue;
            }
        }
        let one = match b {
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            b'[' => Tok::LBracket,
            b']' => Tok::RBracket,
            b',' => Tok::Comma,
            b';' => Tok::Semi,
            b'.' => Tok::Dot,
            b'?' => Tok::Question,
            b':' => Tok::Colon,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'!' => Tok::Bang,
            b'=' => Tok::Assign,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            _ => Tok::Other,
        };
        out.push(one);
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// OSL Parser

/// Parse an OSL shader source string into its declaration and body AST.
pub fn parse_osl(source: &str) -> Result<OslShader, String> {
    let (clean, macros, has_unknown_include) = preprocess(source);
    let toks = lex_osl(&clean, &macros);
    let mut p = OslParser { toks, pos: 0 };
    let mut helpers = HashMap::new();
    while !matches!(p.peek(0), Tok::Eof) {
        if let Tok::Ident(kw) = p.peek(0)
            && matches!(
                kw.as_str(),
                "shader" | "surface" | "displacement" | "volume"
            )
        {
            let kind = kw.clone();
            p.pos += 1;
            let name = p.expect_ident()?;
            p.skip_metadata();
            let params = p.parse_shader_params()?;
            let body = p.parse_block()?;
            return Ok(OslShader {
                kind,
                name,
                params,
                helpers,
                body,
                has_unknown_include,
            });
        }
        if let Some(ret) = p.try_parse_type()
            && let Ok(fname) = p.expect_ident()
            && matches!(p.peek(0), Tok::LParen)
        {
            let fparams = p.parse_func_params()?;
            p.skip_metadata();
            if matches!(p.peek(0), Tok::Semi) {
                p.pos += 1;
                continue;
            }
            let body = p.parse_block()?;
            helpers.insert(
                fname,
                OslFunc {
                    ret,
                    params: fparams,
                    body,
                },
            );
            continue;
        }
        return Err(format!("unexpected top-level token {:?}", p.peek(0)));
    }
    Err("no shader declaration found".into())
}

struct OslParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl OslParser {
    fn peek(&self, off: usize) -> &Tok {
        self.toks.get(self.pos + off).unwrap_or(&Tok::Eof)
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        if self.peek(0) == expected {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("expected {expected:?}, got {:?}", self.peek(0)))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        if let Tok::Ident(s) = self.peek(0).clone() {
            self.pos += 1;
            Ok(s)
        } else {
            Err(format!("expected identifier, got {:?}", self.peek(0)))
        }
    }

    fn skip_metadata(&mut self) {
        while matches!(self.peek(0), Tok::LBracket) && matches!(self.peek(1), Tok::LBracket) {
            self.pos += 2;
            let mut depth = 2usize;
            while depth > 0 && !matches!(self.peek(0), Tok::Eof) {
                match self.peek(0) {
                    Tok::LBracket => depth += 1,
                    Tok::RBracket => depth -= 1,
                    _ => {}
                }
                self.pos += 1;
            }
        }
    }

    fn try_parse_type(&mut self) -> Option<OslType> {
        let Tok::Ident(s) = self.peek(0) else {
            return None;
        };
        let ty = match s.as_str() {
            "float" => OslType::Float,
            "int" => OslType::Int,
            "color" => OslType::Color,
            "point" => OslType::Point,
            "vector" => OslType::Vector,
            "normal" => OslType::Normal,
            "string" => OslType::String,
            "matrix" => OslType::Matrix,
            "void" => OslType::Void,
            "closure" => {
                if matches!(self.peek(1), Tok::Ident(c) if c == "color") {
                    self.pos += 2;
                    return Some(OslType::Closure);
                }
                return None;
            }
            _ => return None,
        };
        self.pos += 1;
        Some(ty)
    }

    fn parse_shader_params(&mut self) -> Result<Vec<OslParam>, String> {
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek(0), Tok::RParen | Tok::Eof) {
            let is_output = if matches!(self.peek(0), Tok::Ident(s) if s == "output") {
                self.pos += 1;
                true
            } else {
                false
            };
            let ty = self
                .try_parse_type()
                .ok_or_else(|| format!("expected parameter type, got {:?}", self.peek(0)))?;
            let name = self.expect_ident()?;
            // Skip fixed-size array brackets in declaration (flagged unsupported on SVM).
            if matches!(self.peek(0), Tok::LBracket) && !matches!(self.peek(1), Tok::LBracket) {
                return Err("array shader parameters require OSL runtime".into());
            }
            let default_expr = if matches!(self.peek(0), Tok::Assign) {
                self.pos += 1;
                Some(self.parse_expr()?)
            } else {
                None
            };
            self.skip_metadata();
            let default = extract_default(ty, default_expr.as_ref());
            params.push(OslParam {
                name,
                ty,
                is_output,
                default,
                default_expr,
            });
            if matches!(self.peek(0), Tok::Comma) {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok(params)
    }

    fn parse_func_params(&mut self) -> Result<Vec<(OslType, String, bool)>, String> {
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek(0), Tok::RParen | Tok::Eof) {
            let is_out = if matches!(self.peek(0), Tok::Ident(s) if s == "output") {
                self.pos += 1;
                true
            } else {
                false
            };
            let ty = self
                .try_parse_type()
                .ok_or_else(|| format!("expected helper param type, got {:?}", self.peek(0)))?;
            let name = self.expect_ident()?;
            params.push((ty, name, is_out));
            if matches!(self.peek(0), Tok::Comma) {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok(params)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        while !matches!(self.peek(0), Tok::RBrace | Tok::Eof) {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt_or_block(&mut self) -> Result<Vec<Stmt>, String> {
        if matches!(self.peek(0), Tok::LBrace) {
            self.parse_block()
        } else {
            Ok(vec![self.parse_stmt()?])
        }
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        if matches!(self.peek(0), Tok::Semi) {
            self.pos += 1;
            return Ok(Stmt::Expr(Expr::Num(0.0)));
        }
        if let Tok::Ident(kw) = self.peek(0).clone() {
            match kw.as_str() {
                "if" => {
                    self.pos += 1;
                    self.expect(&Tok::LParen)?;
                    let cond = self.parse_expr()?;
                    self.expect(&Tok::RParen)?;
                    let then_b = self.parse_stmt_or_block()?;
                    let else_b = if matches!(self.peek(0), Tok::Ident(s) if s == "else") {
                        self.pos += 1;
                        self.parse_stmt_or_block()?
                    } else {
                        Vec::new()
                    };
                    return Ok(Stmt::If {
                        cond,
                        then_b,
                        else_b,
                    });
                }
                "for" => {
                    self.pos += 1;
                    self.expect(&Tok::LParen)?;
                    let init = if matches!(self.peek(0), Tok::Semi) {
                        self.pos += 1;
                        None
                    } else {
                        Some(Box::new(self.parse_stmt()?))
                    };
                    let cond = if matches!(self.peek(0), Tok::Semi) {
                        None
                    } else {
                        Some(self.parse_expr()?)
                    };
                    self.expect(&Tok::Semi)?;
                    let step = if matches!(self.peek(0), Tok::RParen) {
                        None
                    } else {
                        Some(Box::new(self.parse_simple_stmt()?))
                    };
                    self.expect(&Tok::RParen)?;
                    let body = self.parse_stmt_or_block()?;
                    return Ok(Stmt::For {
                        init,
                        cond,
                        step,
                        body,
                    });
                }
                "while" | "do" => {
                    // Skip cleanly so header/params remain parsed for Path 2.
                    self.pos += 1;
                    if matches!(self.peek(0), Tok::LParen) {
                        self.skip_balanced(Tok::LParen, Tok::RParen);
                    }
                    if matches!(self.peek(0), Tok::LBrace) {
                        self.skip_balanced(Tok::LBrace, Tok::RBrace);
                    } else {
                        while !matches!(self.peek(0), Tok::Semi | Tok::Eof) {
                            self.pos += 1;
                        }
                        if matches!(self.peek(0), Tok::Semi) {
                            self.pos += 1;
                        }
                    }
                    return Ok(Stmt::Unsupported);
                }
                "return" => {
                    self.pos += 1;
                    if matches!(self.peek(0), Tok::Semi) {
                        self.pos += 1;
                        return Ok(Stmt::Return(None));
                    }
                    let e = self.parse_expr()?;
                    self.expect(&Tok::Semi)?;
                    return Ok(Stmt::Return(Some(e)));
                }
                _ => {}
            }
        }
        let saved = self.pos;
        if let Some(ty) = self.try_parse_type() {
            if matches!(self.peek(0), Tok::Ident(_)) {
                let mut items = Vec::new();
                loop {
                    let name = self.expect_ident()?;
                    if matches!(self.peek(0), Tok::LBracket) {
                        while !matches!(self.peek(0), Tok::Semi | Tok::Eof) {
                            self.pos += 1;
                        }
                        if matches!(self.peek(0), Tok::Semi) {
                            self.pos += 1;
                        }
                        return Ok(Stmt::Unsupported);
                    }
                    let init = if matches!(self.peek(0), Tok::Assign) {
                        self.pos += 1;
                        Some(self.parse_expr()?)
                    } else {
                        None
                    };
                    items.push((name, init));
                    if matches!(self.peek(0), Tok::Comma) {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::Semi)?;
                return Ok(Stmt::Decl(ty, items));
            }
            self.pos = saved;
        }
        let stmt = self.parse_simple_stmt()?;
        self.expect(&Tok::Semi)?;
        Ok(stmt)
    }

    fn skip_balanced(&mut self, open: Tok, close: Tok) {
        let mut depth = 0usize;
        while !matches!(self.peek(0), Tok::Eof) {
            if self.peek(0) == &open {
                depth += 1;
            } else if self.peek(0) == &close {
                depth -= 1;
                self.pos += 1;
                if depth == 0 {
                    return;
                }
                continue;
            }
            self.pos += 1;
        }
    }

    fn parse_simple_stmt(&mut self) -> Result<Stmt, String> {
        if matches!(self.peek(0), Tok::PlusPlus | Tok::MinusMinus)
            && let Tok::Ident(name) = self.peek(1).clone()
        {
            let op = if matches!(self.peek(0), Tok::PlusPlus) {
                AssignOp::Add
            } else {
                AssignOp::Sub
            };
            self.pos += 2;
            return Ok(Stmt::Assign {
                name,
                comp: None,
                op,
                value: Expr::Num(1.0),
            });
        }
        if let Tok::Ident(name) = self.peek(0).clone() {
            if matches!(self.peek(1), Tok::PlusPlus | Tok::MinusMinus) {
                let op = if matches!(self.peek(1), Tok::PlusPlus) {
                    AssignOp::Add
                } else {
                    AssignOp::Sub
                };
                self.pos += 2;
                return Ok(Stmt::Assign {
                    name,
                    comp: None,
                    op,
                    value: Expr::Num(1.0),
                });
            }
            if let Some(op) = assign_op(self.peek(1)) {
                self.pos += 2;
                let value = self.parse_expr()?;
                return Ok(Stmt::Assign {
                    name,
                    comp: None,
                    op,
                    value,
                });
            }
            if matches!(self.peek(1), Tok::LBracket)
                && let Tok::Num(idx, true) = self.peek(2).clone()
                && matches!(self.peek(3), Tok::RBracket)
                && let Some(op) = assign_op(self.peek(4))
            {
                let c = idx as usize;
                if c < 3 {
                    self.pos += 5;
                    let value = self.parse_expr()?;
                    return Ok(Stmt::Assign {
                        name,
                        comp: Some(c),
                        op,
                        value,
                    });
                }
            }
            if matches!(self.peek(1), Tok::Dot)
                && let Tok::Ident(field) = self.peek(2).clone()
                && let Some(c) = comp_index(&field)
                && let Some(op) = assign_op(self.peek(3))
            {
                self.pos += 4;
                let value = self.parse_expr()?;
                return Ok(Stmt::Assign {
                    name,
                    comp: Some(c),
                    op,
                    value,
                });
            }
        }
        Ok(Stmt::Expr(self.parse_expr()?))
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        let cond = self.parse_or()?;
        if matches!(self.peek(0), Tok::Question) {
            self.pos += 1;
            let t = self.parse_expr()?;
            self.expect(&Tok::Colon)?;
            let e = self.parse_expr()?;
            return Ok(Expr::Ternary(Box::new(cond), Box::new(t), Box::new(e)));
        }
        Ok(cond)
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_and()?;
        while matches!(self.peek(0), Tok::Or) {
            self.pos += 1;
            l = Expr::Binary(BinOp::Or, Box::new(l), Box::new(self.parse_and()?));
        }
        Ok(l)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_eq()?;
        while matches!(self.peek(0), Tok::And) {
            self.pos += 1;
            l = Expr::Binary(BinOp::And, Box::new(l), Box::new(self.parse_eq()?));
        }
        Ok(l)
    }

    fn parse_eq(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_rel()?;
        loop {
            let op = match self.peek(0) {
                Tok::Eq => BinOp::Eq,
                Tok::Ne => BinOp::Ne,
                _ => break,
            };
            self.pos += 1;
            l = Expr::Binary(op, Box::new(l), Box::new(self.parse_rel()?));
        }
        Ok(l)
    }

    fn parse_rel(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_add()?;
        loop {
            let op = match self.peek(0) {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                _ => break,
            };
            self.pos += 1;
            l = Expr::Binary(op, Box::new(l), Box::new(self.parse_add()?));
        }
        Ok(l)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_mul()?;
        loop {
            let op = match self.peek(0) {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.pos += 1;
            l = Expr::Binary(op, Box::new(l), Box::new(self.parse_mul()?));
        }
        Ok(l)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut l = self.parse_unary()?;
        loop {
            let op = match self.peek(0) {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Mod,
                _ => break,
            };
            self.pos += 1;
            l = Expr::Binary(op, Box::new(l), Box::new(self.parse_unary()?));
        }
        Ok(l)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek(0) {
            Tok::Plus => {
                self.pos += 1;
                self.parse_unary()
            }
            Tok::Minus => {
                self.pos += 1;
                Ok(Expr::Unary(UnOp::Neg, Box::new(self.parse_unary()?)))
            }
            Tok::Bang => {
                self.pos += 1;
                Ok(Expr::Unary(UnOp::Not, Box::new(self.parse_unary()?)))
            }
            Tok::LParen => {
                // Check C-style cast `(float)x`, `(color)x`, etc.
                let saved = self.pos;
                self.pos += 1;
                if let Some(ty) = self.try_parse_type()
                    && matches!(self.peek(0), Tok::RParen)
                {
                    self.pos += 1;
                    let inner = self.parse_unary()?;
                    return Ok(Expr::Construct(ty, vec![inner]));
                }
                self.pos = saved;
                self.parse_postfix()
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_primary()?;
        loop {
            match self.peek(0) {
                Tok::LBracket if !matches!(self.peek(1), Tok::LBracket) => {
                    self.pos += 1;
                    let idx = self.parse_expr()?;
                    self.expect(&Tok::RBracket)?;
                    e = Expr::Index(Box::new(e), Box::new(idx));
                }
                Tok::Dot => {
                    self.pos += 1;
                    let f = self.expect_ident()?;
                    let c = comp_index(&f).ok_or_else(|| format!("unknown field '.{f}'"))?;
                    e = Expr::Comp(Box::new(e), c);
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.peek(0).clone() {
            Tok::Num(v, _) => {
                self.pos += 1;
                Ok(Expr::Num(v))
            }
            Tok::Str(s) => {
                self.pos += 1;
                Ok(Expr::Str(s))
            }
            Tok::LParen => {
                self.pos += 1;
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::Ident(name) => {
                let saved = self.pos;
                if let Some(ty) = self.try_parse_type()
                    && matches!(self.peek(0), Tok::LParen)
                {
                    let args = self.parse_args()?;
                    return Ok(Expr::Construct(ty, args));
                }
                self.pos = saved + 1;
                if matches!(self.peek(0), Tok::LParen) {
                    let args = self.parse_args()?;
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            other => Err(format!("unexpected token in expression: {other:?}")),
        }
    }

    fn parse_args(&mut self) -> Result<Vec<Expr>, String> {
        self.expect(&Tok::LParen)?;
        let mut args = Vec::new();
        while !matches!(self.peek(0), Tok::RParen | Tok::Eof) {
            args.push(self.parse_expr()?);
            if matches!(self.peek(0), Tok::Comma) {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok(args)
    }
}

fn assign_op(tok: &Tok) -> Option<AssignOp> {
    match tok {
        Tok::Assign => Some(AssignOp::Set),
        Tok::PlusEq => Some(AssignOp::Add),
        Tok::MinusEq => Some(AssignOp::Sub),
        Tok::StarEq => Some(AssignOp::Mul),
        Tok::SlashEq => Some(AssignOp::Div),
        _ => None,
    }
}

fn comp_index(name: &str) -> Option<usize> {
    match name {
        "x" | "r" => Some(0),
        "y" | "g" => Some(1),
        "z" | "b" => Some(2),
        _ => None,
    }
}

fn const_f32(e: &Expr) -> Option<f32> {
    match e {
        Expr::Num(v) => Some(*v),
        Expr::Unary(UnOp::Neg, a) => const_f32(a).map(|v| -v),
        Expr::Ident(n) => osl_const(n),
        _ => None,
    }
}

fn osl_const(name: &str) -> Option<f32> {
    match name {
        "M_PI" => Some(std::f32::consts::PI),
        "M_PI_2" => Some(std::f32::consts::FRAC_PI_2),
        "M_PI_4" => Some(std::f32::consts::FRAC_PI_4),
        "M_2PI" => Some(std::f32::consts::TAU),
        "M_4PI" => Some(std::f32::consts::TAU * 2.0),
        "M_1_PI" => Some(std::f32::consts::FRAC_1_PI),
        "M_2_PI" => Some(std::f32::consts::FRAC_2_PI),
        "M_E" => Some(std::f32::consts::E),
        "M_SQRT2" => Some(std::f32::consts::SQRT_2),
        "M_SQRT1_2" => Some(std::f32::consts::FRAC_1_SQRT_2),
        "M_LN2" => Some(std::f32::consts::LN_2),
        "M_LN10" => Some(std::f32::consts::LN_10),
        "FLT_MAX" => Some(f32::MAX),
        _ => None,
    }
}

fn extract_default(ty: OslType, expr: Option<&Expr>) -> OslDefault {
    let Some(e) = expr else {
        return OslDefault::None;
    };
    if let Expr::Ident(n) = e
        && matches!(n.as_str(), "P" | "N" | "Ng" | "I" | "u" | "v")
    {
        return OslDefault::Global(n.clone());
    }
    match ty {
        OslType::Float => const_f32(e).map_or(OslDefault::None, OslDefault::Float),
        OslType::Int => const_f32(e).map_or(OslDefault::None, |v| OslDefault::Int(v as i32)),
        OslType::String => match e {
            Expr::Str(s) => OslDefault::String(s.clone()),
            _ => OslDefault::None,
        },
        OslType::Color | OslType::Point | OslType::Vector | OslType::Normal => match e {
            Expr::Construct(_, args) if args.len() == 3 => {
                if let (Some(x), Some(y), Some(z)) = (
                    const_f32(&args[0]),
                    const_f32(&args[1]),
                    const_f32(&args[2]),
                ) {
                    OslDefault::Vec3([x, y, z])
                } else {
                    OslDefault::None
                }
            }
            Expr::Construct(_, args) if args.len() == 1 => {
                const_f32(&args[0]).map_or(OslDefault::None, |v| OslDefault::Vec3([v; 3]))
            }
            _ => const_f32(e).map_or(OslDefault::None, |v| OslDefault::Vec3([v; 3])),
        },
        _ => OslDefault::None,
    }
}

// ---------------------------------------------------------------------------
// Path 1: Native BSG1 Cycles SVM Lowerer

#[derive(Clone, Debug, PartialEq)]
enum Sig {
    ConstF(f32),
    ConstV([f32; 3]),
    /// A node output socket in the graph.
    NodeF(u32, &'static str),
    NodeV(u32, &'static str),
    /// A linked Blender input socket (deferred sink connection).
    InF(u64),
    InV(u64),
    Str(String),
    Closure(ClosureSig),
}

#[derive(Clone, Debug, PartialEq)]
enum ClosureSig {
    Zero,
    Diffuse {
        weight: Box<Sig>,
        normal: Option<Box<Sig>>,
        roughness: Box<Sig>,
    },
    Glossy {
        weight: Box<Sig>,
        normal: Option<Box<Sig>>,
        roughness: Box<Sig>,
        dist: &'static str,
    },
    Refraction {
        weight: Box<Sig>,
        normal: Option<Box<Sig>>,
        roughness: Box<Sig>,
        ior: Box<Sig>,
        dist: &'static str,
    },
    Emission {
        color: Box<Sig>,
        strength: Box<Sig>,
    },
    Background {
        color: Box<Sig>,
        strength: Box<Sig>,
    },
    Transparent {
        weight: Box<Sig>,
    },
    Translucent {
        weight: Box<Sig>,
        normal: Option<Box<Sig>>,
    },
    Add(Box<ClosureSig>, Box<ClosureSig>),
    Mix(Box<ClosureSig>, Box<ClosureSig>, Box<Sig>),
    Input(u64),
}

struct SvmBuilder<'a> {
    shader: &'a OslShader,
    nodes: &'a mut BTreeMap<u32, Node>,
    links: &'a mut Vec<Link>,
    next_id: &'a mut u32,
    sinks: Vec<(u64, u32, &'static str, LinkKind)>,
    geom_node: Option<u32>,
    param_sep: Option<u32>,
    call_depth: usize,
}

fn lower_to_svm(
    shader: &OslShader,
    in_sockets: &[Socket],
    out_sockets: &[Socket],
    linked_inputs: &HashSet<u64>,
    nodes: &mut BTreeMap<u32, Node>,
    links: &mut Vec<Link>,
    next_id: &mut u32,
) -> Result<LoweredScript, String> {
    let mut b = SvmBuilder {
        shader,
        nodes,
        links,
        next_id,
        sinks: Vec::new(),
        geom_node: None,
        param_sep: None,
        call_depth: 0,
    };
    let mut env: HashMap<String, Sig> = HashMap::new();
    for p in &shader.params {
        if matches!(p.ty, OslType::Matrix) {
            return Err("matrix parameter requires OSL runtime".into());
        }
        if p.is_output {
            let init = if let Some(de) = &p.default_expr {
                let v = b.eval_expr(de, &env)?;
                b.coerce(v, p.ty)?
            } else {
                default_sig(p.ty)
            };
            env.insert(p.name.clone(), init);
            continue;
        }
        let sock = in_sockets
            .iter()
            .find(|s| s.name == p.name || s.identifier == p.name);
        if let Some(s) = sock
            && linked_inputs.contains(&s.old)
        {
            let sig = match p.ty {
                OslType::Float | OslType::Int => Sig::InF(s.old),
                OslType::Color | OslType::Point | OslType::Vector | OslType::Normal => {
                    Sig::InV(s.old)
                }
                OslType::Closure => Sig::Closure(ClosureSig::Input(s.old)),
                OslType::String => return Err("linked string input requires OSL runtime".into()),
                _ => return Err("unsupported input type".into()),
            };
            env.insert(p.name.clone(), sig);
        } else if let Some(s) = sock
            && !matches!(p.default, OslDefault::Global(_))
            && !matches!(s.default, SocketValue::None)
        {
            let sig = match p.ty {
                OslType::Float => Sig::ConstF(s.float()),
                OslType::Int => Sig::ConstF(match s.default {
                    SocketValue::Int(i) => i as f32,
                    SocketValue::Bool(v) => f32::from(v),
                    _ => s.float().trunc(),
                }),
                OslType::Color | OslType::Point | OslType::Vector | OslType::Normal => {
                    Sig::ConstV(s.vector())
                }
                OslType::String => match &s.default {
                    SocketValue::String(t) => Sig::Str(t.clone()),
                    _ => Sig::Str(String::new()),
                },
                OslType::Closure => Sig::Closure(ClosureSig::Zero),
                _ => default_sig(p.ty),
            };
            env.insert(p.name.clone(), sig);
        } else if let Some(s) = sock
            && matches!(p.default, OslDefault::Global(_))
            && matches!(s.default, SocketValue::Vector(v) if v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0)
        {
            env.insert(p.name.clone(), Sig::ConstV(s.vector()));
        } else if let Some(de) = &p.default_expr {
            let v = b.eval_expr(de, &env)?;
            let v = b.coerce(v, p.ty)?;
            env.insert(p.name.clone(), v);
        } else {
            env.insert(p.name.clone(), default_sig(p.ty));
        }
    }

    let mut ret = None;
    b.exec_block(&shader.body, &mut env, &mut ret)?;

    let mut outputs = HashMap::new();
    for p in shader.params.iter().filter(|p| p.is_output) {
        let sig = env
            .get(&p.name)
            .cloned()
            .unwrap_or_else(|| default_sig(p.ty));
        let (nid, out_key) = b.materialize_output(sig, p.ty)?;
        outputs.insert(p.name.clone(), (nid, out_key));
        if let Some(s) = out_sockets
            .iter()
            .find(|s| s.name == p.name || s.identifier == p.name)
        {
            outputs.insert(s.name.clone(), (nid, out_key));
            outputs.insert(s.identifier.clone(), (nid, out_key));
        }
    }
    if outputs.is_empty() {
        return Err("shader has no outputs".into());
    }
    Ok(LoweredScript {
        path: LowerPath::Svm,
        outputs,
        input_sinks: b.sinks,
        asset: None,
    })
}

fn default_sig(ty: OslType) -> Sig {
    match ty {
        OslType::Float | OslType::Int => Sig::ConstF(0.0),
        OslType::Color | OslType::Point | OslType::Vector | OslType::Normal => {
            Sig::ConstV([0.0; 3])
        }
        OslType::String => Sig::Str(String::new()),
        OslType::Closure => Sig::Closure(ClosureSig::Zero),
        _ => Sig::ConstF(0.0),
    }
}

fn is_vec(s: &Sig) -> bool {
    matches!(s, Sig::ConstV(_) | Sig::NodeV(_, _) | Sig::InV(_))
}

impl<'a> SvmBuilder<'a> {
    fn alloc(&mut self, ty: &'static str, params: BTreeMap<&'static str, Value>) -> u32 {
        let id = *self.next_id;
        *self.next_id += 1;
        self.nodes.insert(id, Node { ty, params });
        id
    }

    fn geom(&mut self) -> u32 {
        if let Some(id) = self.geom_node {
            return id;
        }
        let id = self.alloc("geometry", BTreeMap::new());
        self.geom_node = Some(id);
        id
    }

    fn parametric_sep(&mut self) -> u32 {
        if let Some(id) = self.param_sep {
            return id;
        }
        let g = self.geom();
        let sep = self.alloc("separate_xyz", BTreeMap::new());
        self.links.push(Link {
            src: g,
            out: "parametric",
            dst: sep,
            inlet: "vector",
        });
        self.param_sep = Some(sep);
        sep
    }

    fn bind_f(&mut self, dst: u32, inlet: &'static str, sig: &Sig) -> Result<(), String> {
        match sig {
            Sig::ConstF(v) => {
                let v = if v.is_finite() { *v } else { 0.0 };
                self.nodes
                    .get_mut(&dst)
                    .unwrap()
                    .params
                    .insert(inlet, Value::F32(v));
            }
            Sig::NodeF(src, out) | Sig::NodeV(src, out) => {
                self.nodes.get_mut(&dst).unwrap().params.remove(inlet);
                self.links.push(Link {
                    src: *src,
                    out,
                    dst,
                    inlet,
                });
            }
            Sig::InF(old) | Sig::InV(old) => {
                self.nodes.get_mut(&dst).unwrap().params.remove(inlet);
                self.sinks.push((*old, dst, inlet, LinkKind::Float));
            }
            Sig::ConstV(v) => {
                let avg = (v[0] + v[1] + v[2]) / 3.0;
                self.nodes
                    .get_mut(&dst)
                    .unwrap()
                    .params
                    .insert(inlet, Value::F32(avg));
            }
            _ => return Err("expected scalar signal".into()),
        }
        Ok(())
    }

    fn bind_v(&mut self, dst: u32, inlet: &'static str, sig: &Sig) -> Result<(), String> {
        match sig {
            Sig::ConstV(v) => {
                let clean = v.map(|x| if x.is_finite() { x } else { 0.0 });
                self.nodes
                    .get_mut(&dst)
                    .unwrap()
                    .params
                    .insert(inlet, Value::F3(clean));
            }
            Sig::ConstF(v) => {
                let x = if v.is_finite() { *v } else { 0.0 };
                self.nodes
                    .get_mut(&dst)
                    .unwrap()
                    .params
                    .insert(inlet, Value::F3([x; 3]));
            }
            Sig::NodeV(src, out) | Sig::NodeF(src, out) => {
                self.nodes.get_mut(&dst).unwrap().params.remove(inlet);
                self.links.push(Link {
                    src: *src,
                    out,
                    dst,
                    inlet,
                });
            }
            Sig::InV(old) | Sig::InF(old) => {
                self.nodes.get_mut(&dst).unwrap().params.remove(inlet);
                self.sinks.push((*old, dst, inlet, LinkKind::Vector));
            }
            _ => return Err("expected vector signal".into()),
        }
        Ok(())
    }

    fn math1(&mut self, op: &'static str, a: &Sig) -> Result<Sig, String> {
        if let Sig::ConstF(x) = *a
            && let Some(r) = fold_math1(op, x)
        {
            return Ok(Sig::ConstF(r));
        }
        let id = self.alloc(
            "math",
            BTreeMap::from([("math_type", Value::Enum(op.into()))]),
        );
        self.bind_f(id, "value1", a)?;
        Ok(Sig::NodeF(id, "value"))
    }

    fn math2(&mut self, op: &'static str, a: &Sig, b: &Sig) -> Result<Sig, String> {
        if let (Sig::ConstF(x), Sig::ConstF(y)) = (a, b)
            && let Some(r) = fold_math2(op, *x, *y)
        {
            return Ok(Sig::ConstF(r));
        }
        let id = self.alloc(
            "math",
            BTreeMap::from([("math_type", Value::Enum(op.into()))]),
        );
        self.bind_f(id, "value1", a)?;
        self.bind_f(id, "value2", b)?;
        Ok(Sig::NodeF(id, "value"))
    }

    fn vmath1(&mut self, op: &'static str, a: &Sig, scalar_out: bool) -> Result<Sig, String> {
        let id = self.alloc(
            "vector_math",
            BTreeMap::from([("math_type", Value::Enum(op.into()))]),
        );
        self.bind_v(id, "vector1", a)?;
        Ok(if scalar_out {
            Sig::NodeF(id, "value")
        } else {
            Sig::NodeV(id, "vector")
        })
    }

    fn vmath2(
        &mut self,
        op: &'static str,
        a: &Sig,
        b: &Sig,
        scalar_out: bool,
    ) -> Result<Sig, String> {
        if let (Some(x), Some(y)) = (as_const_v(a), as_const_v(b))
            && let Some(r) = fold_vmath2(op, x, y)
        {
            return Ok(r);
        }
        let id = self.alloc(
            "vector_math",
            BTreeMap::from([("math_type", Value::Enum(op.into()))]),
        );
        self.bind_v(id, "vector1", a)?;
        self.bind_v(id, "vector2", b)?;
        Ok(if scalar_out {
            Sig::NodeF(id, "value")
        } else {
            Sig::NodeV(id, "vector")
        })
    }

    fn sep_xyz(&mut self, v: &Sig) -> Result<[Sig; 3], String> {
        if let Some(c) = as_const_v(v) {
            return Ok([Sig::ConstF(c[0]), Sig::ConstF(c[1]), Sig::ConstF(c[2])]);
        }
        let id = self.alloc("separate_xyz", BTreeMap::new());
        self.bind_v(id, "vector", v)?;
        Ok([
            Sig::NodeF(id, "x"),
            Sig::NodeF(id, "y"),
            Sig::NodeF(id, "z"),
        ])
    }

    fn comb_xyz(&mut self, x: &Sig, y: &Sig, z: &Sig) -> Result<Sig, String> {
        if let (Sig::ConstF(a), Sig::ConstF(b), Sig::ConstF(c)) = (x, y, z) {
            return Ok(Sig::ConstV([*a, *b, *c]));
        }
        let id = self.alloc("combine_xyz", BTreeMap::new());
        self.bind_f(id, "x", x)?;
        self.bind_f(id, "y", y)?;
        self.bind_f(id, "z", z)?;
        Ok(Sig::NodeV(id, "vector"))
    }

    fn bool01(&mut self, s: &Sig) -> Result<Sig, String> {
        if let Sig::ConstF(v) = *s {
            return Ok(Sig::ConstF(if v != 0.0 { 1.0 } else { 0.0 }));
        }
        let a = self.math1("absolute", s)?;
        self.math2("greater_than", &a, &Sig::ConstF(0.0))
    }

    fn mix_sig(&mut self, a: &Sig, b: &Sig, fac: &Sig) -> Result<Sig, String> {
        if let Sig::ConstF(f) = *fac {
            if f == 0.0 {
                return Ok(a.clone());
            }
            if f == 1.0 {
                return Ok(b.clone());
            }
        }
        match (a, b) {
            (Sig::Closure(ca), Sig::Closure(cb)) => Ok(Sig::Closure(ClosureSig::Mix(
                Box::new(ca.clone()),
                Box::new(cb.clone()),
                Box::new(fac.clone()),
            ))),
            _ if is_vec(a) || is_vec(b) => {
                if is_vec(fac) {
                    let id = self.alloc(
                        "mix_vector_non_uniform",
                        BTreeMap::from([("use_clamp", Value::Bool(false))]),
                    );
                    self.bind_v(id, "a", a)?;
                    self.bind_v(id, "b", b)?;
                    self.bind_v(id, "fac", fac)?;
                    Ok(Sig::NodeV(id, "result"))
                } else {
                    let id = self.alloc(
                        "mix_vector",
                        BTreeMap::from([("use_clamp", Value::Bool(false))]),
                    );
                    self.bind_v(id, "a", a)?;
                    self.bind_v(id, "b", b)?;
                    self.bind_f(id, "fac", fac)?;
                    Ok(Sig::NodeV(id, "result"))
                }
            }
            _ => {
                if let (Sig::ConstF(x), Sig::ConstF(y), Sig::ConstF(t)) = (a, b, fac) {
                    return Ok(Sig::ConstF(x * (1.0 - t) + y * t));
                }
                let id = self.alloc(
                    "mix_float",
                    BTreeMap::from([("use_clamp", Value::Bool(false))]),
                );
                self.bind_f(id, "a", a)?;
                self.bind_f(id, "b", b)?;
                self.bind_f(id, "fac", fac)?;
                Ok(Sig::NodeF(id, "result"))
            }
        }
    }

    fn coerce(&mut self, s: Sig, ty: OslType) -> Result<Sig, String> {
        match ty {
            OslType::Closure => match s {
                Sig::Closure(_) => Ok(s),
                Sig::ConstF(0.0) => Ok(Sig::Closure(ClosureSig::Zero)),
                _ => Err("cannot coerce non-closure to closure".into()),
            },
            OslType::Int => match s {
                Sig::ConstF(v) => Ok(Sig::ConstF(v.trunc())),
                _ => self.math1("trunc", &s),
            },
            OslType::Float => Ok(s),
            OslType::Color | OslType::Point | OslType::Vector | OslType::Normal => match s {
                Sig::ConstF(v) => Ok(Sig::ConstV([v; 3])),
                _ => Ok(s),
            },
            OslType::String => match s {
                Sig::Str(_) => Ok(s),
                _ => Err("expected string".into()),
            },
            _ => Err("unsupported type coercion".into()),
        }
    }

    fn scale_closure(&mut self, c: ClosureSig, w: &Sig) -> Result<ClosureSig, String> {
        let mul_w = |b: &mut Self, cur: &Sig, w: &Sig| -> Result<Box<Sig>, String> {
            Ok(Box::new(b.eval_bin(BinOp::Mul, cur.clone(), w.clone())?))
        };
        Ok(match c {
            ClosureSig::Zero => ClosureSig::Zero,
            ClosureSig::Diffuse {
                weight,
                normal,
                roughness,
            } => ClosureSig::Diffuse {
                weight: mul_w(self, &weight, w)?,
                normal,
                roughness,
            },
            ClosureSig::Glossy {
                weight,
                normal,
                roughness,
                dist,
            } => ClosureSig::Glossy {
                weight: mul_w(self, &weight, w)?,
                normal,
                roughness,
                dist,
            },
            ClosureSig::Refraction {
                weight,
                normal,
                roughness,
                ior,
                dist,
            } => ClosureSig::Refraction {
                weight: mul_w(self, &weight, w)?,
                normal,
                roughness,
                ior,
                dist,
            },
            ClosureSig::Emission { color, strength } => {
                if is_vec(w) {
                    ClosureSig::Emission {
                        color: mul_w(self, &color, w)?,
                        strength,
                    }
                } else {
                    ClosureSig::Emission {
                        color,
                        strength: mul_w(self, &strength, w)?,
                    }
                }
            }
            ClosureSig::Background { color, strength } => {
                if is_vec(w) {
                    ClosureSig::Background {
                        color: mul_w(self, &color, w)?,
                        strength,
                    }
                } else {
                    ClosureSig::Background {
                        color,
                        strength: mul_w(self, &strength, w)?,
                    }
                }
            }
            ClosureSig::Transparent { weight } => ClosureSig::Transparent {
                weight: mul_w(self, &weight, w)?,
            },
            ClosureSig::Translucent { weight, normal } => ClosureSig::Translucent {
                weight: mul_w(self, &weight, w)?,
                normal,
            },
            ClosureSig::Add(a, b) => ClosureSig::Add(
                Box::new(self.scale_closure(*a, w)?),
                Box::new(self.scale_closure(*b, w)?),
            ),
            ClosureSig::Mix(a, b, f) => ClosureSig::Mix(
                Box::new(self.scale_closure(*a, w)?),
                Box::new(self.scale_closure(*b, w)?),
                f,
            ),
            ClosureSig::Input(_) => {
                return Err("scaling a linked closure input requires OSL runtime".into());
            }
        })
    }

    fn emit_closure(&mut self, c: ClosureSig) -> Result<(u32, &'static str), String> {
        match c {
            ClosureSig::Zero => {
                let id = self.alloc(
                    "emission",
                    BTreeMap::from([
                        ("color", Value::F3([0.0; 3])),
                        ("strength", Value::F32(0.0)),
                    ]),
                );
                Ok((id, "emission"))
            }
            ClosureSig::Diffuse {
                weight,
                normal,
                roughness,
            } => {
                let id = self.alloc("diffuse_bsdf", BTreeMap::new());
                self.bind_v(id, "color", &weight)?;
                self.bind_f(id, "roughness", &roughness)?;
                if let Some(n) = normal {
                    self.bind_v(id, "normal", &n)?;
                }
                Ok((id, "BSDF"))
            }
            ClosureSig::Glossy {
                weight,
                normal,
                roughness,
                dist,
            } => {
                let id = self.alloc(
                    "glossy_bsdf",
                    BTreeMap::from([("distribution", Value::Enum(dist.into()))]),
                );
                self.bind_v(id, "color", &weight)?;
                self.bind_f(id, "roughness", &roughness)?;
                if let Some(n) = normal {
                    self.bind_v(id, "normal", &n)?;
                }
                Ok((id, "BSDF"))
            }
            ClosureSig::Refraction {
                weight,
                normal,
                roughness,
                ior,
                dist,
            } => {
                let id = self.alloc(
                    "refraction_bsdf",
                    BTreeMap::from([("distribution", Value::Enum(dist.into()))]),
                );
                self.bind_v(id, "color", &weight)?;
                self.bind_f(id, "roughness", &roughness)?;
                self.bind_f(id, "IOR", &ior)?;
                if let Some(n) = normal {
                    self.bind_v(id, "normal", &n)?;
                }
                Ok((id, "BSDF"))
            }
            ClosureSig::Emission { color, strength } => {
                let id = self.alloc("emission", BTreeMap::new());
                self.bind_v(id, "color", &color)?;
                self.bind_f(id, "strength", &strength)?;
                Ok((id, "emission"))
            }
            ClosureSig::Background { color, strength } => {
                let id = self.alloc("background_shader", BTreeMap::new());
                self.bind_v(id, "color", &color)?;
                self.bind_f(id, "strength", &strength)?;
                Ok((id, "background"))
            }
            ClosureSig::Transparent { weight } => {
                let id = self.alloc("transparent_bsdf", BTreeMap::new());
                self.bind_v(id, "color", &weight)?;
                Ok((id, "BSDF"))
            }
            ClosureSig::Translucent { weight, normal } => {
                let id = self.alloc("translucent_bsdf", BTreeMap::new());
                self.bind_v(id, "color", &weight)?;
                if let Some(n) = normal {
                    self.bind_v(id, "normal", &n)?;
                }
                Ok((id, "BSDF"))
            }
            ClosureSig::Add(a, b) => {
                let (a_id, a_out) = self.emit_closure(*a)?;
                let (b_id, b_out) = self.emit_closure(*b)?;
                let id = self.alloc("add_closure", BTreeMap::new());
                self.links.push(Link {
                    src: a_id,
                    out: a_out,
                    dst: id,
                    inlet: "closure1",
                });
                self.links.push(Link {
                    src: b_id,
                    out: b_out,
                    dst: id,
                    inlet: "closure2",
                });
                Ok((id, "closure"))
            }
            ClosureSig::Mix(a, b, fac) => {
                let (a_id, a_out) = self.emit_closure(*a)?;
                let (b_id, b_out) = self.emit_closure(*b)?;
                let id = self.alloc("mix_closure", BTreeMap::new());
                self.bind_f(id, "fac", &fac)?;
                self.links.push(Link {
                    src: a_id,
                    out: a_out,
                    dst: id,
                    inlet: "closure1",
                });
                self.links.push(Link {
                    src: b_id,
                    out: b_out,
                    dst: id,
                    inlet: "closure2",
                });
                Ok((id, "closure"))
            }
            ClosureSig::Input(old) => {
                let id = self.alloc("mix_closure", BTreeMap::from([("fac", Value::F32(0.0))]));
                self.sinks.push((old, id, "closure1", LinkKind::Closure));
                Ok((id, "closure"))
            }
        }
    }

    fn materialize_output(&mut self, sig: Sig, ty: OslType) -> Result<(u32, &'static str), String> {
        match sig {
            Sig::Closure(c) => self.emit_closure(c),
            Sig::NodeF(id, out) | Sig::NodeV(id, out) => Ok((id, out)),
            Sig::ConstF(v) => {
                if ty.is_vec3() {
                    let id = self.alloc("color", BTreeMap::from([("value", Value::F3([v; 3]))]));
                    Ok((id, "color"))
                } else {
                    let id = self.alloc("value", BTreeMap::from([("value", Value::F32(v))]));
                    Ok((id, "value"))
                }
            }
            Sig::ConstV(v) => {
                let id = self.alloc("color", BTreeMap::from([("value", Value::F3(v))]));
                Ok((id, "color"))
            }
            Sig::InF(old) => {
                let id = self.alloc(
                    "math",
                    BTreeMap::from([
                        ("math_type", Value::Enum("add".into())),
                        ("value2", Value::F32(0.0)),
                    ]),
                );
                self.sinks.push((old, id, "value1", LinkKind::Float));
                Ok((id, "value"))
            }
            Sig::InV(old) => {
                let id = self.alloc(
                    "vector_math",
                    BTreeMap::from([
                        ("math_type", Value::Enum("add".into())),
                        ("vector2", Value::F3([0.0; 3])),
                    ]),
                );
                self.sinks.push((old, id, "vector1", LinkKind::Vector));
                Ok((id, "vector"))
            }
            Sig::Str(_) => Err("string output requires OSL runtime".into()),
        }
    }

    fn exec_block(
        &mut self,
        stmts: &[Stmt],
        env: &mut HashMap<String, Sig>,
        ret: &mut Option<Sig>,
    ) -> Result<(), String> {
        for stmt in stmts {
            if ret.is_some() {
                break;
            }
            self.exec_stmt(stmt, env, ret)?;
        }
        Ok(())
    }

    fn exec_stmt(
        &mut self,
        stmt: &Stmt,
        env: &mut HashMap<String, Sig>,
        ret: &mut Option<Sig>,
    ) -> Result<(), String> {
        match stmt {
            Stmt::Unsupported => Err("unsupported statement requires OSL runtime".into()),
            Stmt::Decl(ty, items) => {
                if matches!(ty, OslType::Matrix) {
                    return Err("matrix variable requires OSL runtime".into());
                }
                for (name, init) in items {
                    let val = if let Some(e) = init {
                        let v = self.eval_expr(e, env)?;
                        self.coerce(v, *ty)?
                    } else {
                        default_sig(*ty)
                    };
                    env.insert(name.clone(), val);
                }
                Ok(())
            }
            Stmt::Assign {
                name,
                comp,
                op,
                value,
            } => {
                let rhs = self.eval_expr(value, env)?;
                if let Some(c) = *comp {
                    let cur = env.get(name).cloned().unwrap_or(Sig::ConstV([0.0; 3]));
                    let mut parts = self.sep_xyz(&cur)?;
                    parts[c] = match op {
                        AssignOp::Set => rhs,
                        AssignOp::Add => self.eval_bin(BinOp::Add, parts[c].clone(), rhs)?,
                        AssignOp::Sub => self.eval_bin(BinOp::Sub, parts[c].clone(), rhs)?,
                        AssignOp::Mul => self.eval_bin(BinOp::Mul, parts[c].clone(), rhs)?,
                        AssignOp::Div => self.eval_bin(BinOp::Div, parts[c].clone(), rhs)?,
                    };
                    let combined = self.comb_xyz(&parts[0], &parts[1], &parts[2])?;
                    env.insert(name.clone(), combined);
                } else {
                    let next = match op {
                        AssignOp::Set => rhs,
                        AssignOp::Add => {
                            let cur = env.get(name).cloned().unwrap_or(Sig::ConstF(0.0));
                            self.eval_bin(BinOp::Add, cur, rhs)?
                        }
                        AssignOp::Sub => {
                            let cur = env.get(name).cloned().unwrap_or(Sig::ConstF(0.0));
                            self.eval_bin(BinOp::Sub, cur, rhs)?
                        }
                        AssignOp::Mul => {
                            let cur = env.get(name).cloned().unwrap_or(Sig::ConstF(0.0));
                            self.eval_bin(BinOp::Mul, cur, rhs)?
                        }
                        AssignOp::Div => {
                            let cur = env.get(name).cloned().unwrap_or(Sig::ConstF(0.0));
                            self.eval_bin(BinOp::Div, cur, rhs)?
                        }
                    };
                    env.insert(name.clone(), next);
                }
                Ok(())
            }
            Stmt::If {
                cond,
                then_b,
                else_b,
            } => {
                let c = self.eval_expr(cond, env)?;
                if let Sig::ConstF(cv) = c {
                    if cv != 0.0 {
                        return self.exec_block(then_b, env, ret);
                    } else {
                        return self.exec_block(else_b, env, ret);
                    }
                }
                let mask = self.bool01(&c)?;
                let mut then_env = env.clone();
                let mut else_env = env.clone();
                let mut then_ret = None;
                let mut else_ret = None;
                self.exec_block(then_b, &mut then_env, &mut then_ret)?;
                self.exec_block(else_b, &mut else_env, &mut else_ret)?;
                let keys: Vec<String> = env.keys().cloned().collect();
                for k in keys {
                    let tv = &then_env[&k];
                    let ev = &else_env[&k];
                    if tv != ev {
                        let merged = self.mix_sig(ev, tv, &mask)?;
                        env.insert(k, merged);
                    }
                }
                match (then_ret, else_ret) {
                    (Some(tr), Some(er)) => {
                        *ret = Some(self.mix_sig(&er, &tr, &mask)?);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err("divergent early return requires OSL runtime".into());
                    }
                    (None, None) => {}
                }
                Ok(())
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    self.exec_stmt(i, env, ret)?;
                }
                // Unroll only small statically-bounded loops (e.g. fBM octaves).
                for _ in 0..32 {
                    if let Some(c) = cond {
                        let cv = self.eval_expr(c, env)?;
                        let Sig::ConstF(flag) = cv else {
                            return Err("dynamic for-loop requires OSL runtime".into());
                        };
                        if flag == 0.0 {
                            return Ok(());
                        }
                    } else {
                        return Err("unbounded for-loop requires OSL runtime".into());
                    }
                    self.exec_block(body, env, ret)?;
                    if ret.is_some() {
                        return Ok(());
                    }
                    if let Some(s) = step {
                        self.exec_stmt(s, env, ret)?;
                    }
                }
                Err("for-loop exceeds static unroll limit; using OSL runtime".into())
            }
            Stmt::Return(e) => {
                if let Some(expr) = e {
                    *ret = Some(self.eval_expr(expr, env)?);
                }
                Ok(())
            }
            Stmt::Expr(e) => {
                let _ = self.eval_expr(e, env)?;
                Ok(())
            }
        }
    }

    fn eval_expr(&mut self, expr: &Expr, env: &HashMap<String, Sig>) -> Result<Sig, String> {
        match expr {
            Expr::Num(v) => Ok(Sig::ConstF(*v)),
            Expr::Str(s) => Ok(Sig::Str(s.clone())),
            Expr::Ident(name) => {
                if let Some(v) = env.get(name) {
                    return Ok(v.clone());
                }
                if let Some(c) = osl_const(name) {
                    return Ok(Sig::ConstF(c));
                }
                match name.as_str() {
                    "P" => Ok(Sig::NodeV(self.geom(), "position")),
                    "N" => Ok(Sig::NodeV(self.geom(), "normal")),
                    "Ng" => Ok(Sig::NodeV(self.geom(), "true_normal")),
                    "I" => Ok(Sig::NodeV(self.geom(), "incoming")),
                    "u" => Ok(Sig::NodeF(self.parametric_sep(), "y")),
                    "v" => {
                        let sep = self.parametric_sep();
                        let sum =
                            self.math2("add", &Sig::NodeF(sep, "x"), &Sig::NodeF(sep, "y"))?;
                        self.math2("subtract", &Sig::ConstF(1.0), &sum)
                    }
                    _ => Err(format!("unknown OSL identifier '{name}'")),
                }
            }
            Expr::Unary(UnOp::Neg, a) => {
                let v = self.eval_expr(a, env)?;
                if is_vec(&v) {
                    self.vmath2("subtract", &Sig::ConstV([0.0; 3]), &v, false)
                } else {
                    self.math2("subtract", &Sig::ConstF(0.0), &v)
                }
            }
            Expr::Unary(UnOp::Not, a) => {
                let v = self.eval_expr(a, env)?;
                let b = self.bool01(&v)?;
                self.math2("subtract", &Sig::ConstF(1.0), &b)
            }
            Expr::Binary(op, a, b) => {
                let l = self.eval_expr(a, env)?;
                let r = self.eval_expr(b, env)?;
                self.eval_bin(*op, l, r)
            }
            Expr::Ternary(c, t, e) => {
                let cv = self.eval_expr(c, env)?;
                if let Sig::ConstF(f) = cv {
                    return if f != 0.0 {
                        self.eval_expr(t, env)
                    } else {
                        self.eval_expr(e, env)
                    };
                }
                let mask = self.bool01(&cv)?;
                let tv = self.eval_expr(t, env)?;
                let ev = self.eval_expr(e, env)?;
                self.mix_sig(&ev, &tv, &mask)
            }
            Expr::Construct(ty, args) => match ty {
                OslType::Float if args.len() == 1 => self.eval_expr(&args[0], env),
                OslType::Int if args.len() == 1 => {
                    let v = self.eval_expr(&args[0], env)?;
                    self.math1("trunc", &v)
                }
                OslType::Color | OslType::Point | OslType::Vector | OslType::Normal => {
                    if args.len() == 1 {
                        let v = self.eval_expr(&args[0], env)?;
                        if is_vec(&v) {
                            Ok(v)
                        } else {
                            self.comb_xyz(&v, &v, &v)
                        }
                    } else if args.len() == 3 {
                        let x = self.eval_expr(&args[0], env)?;
                        let y = self.eval_expr(&args[1], env)?;
                        let z = self.eval_expr(&args[2], env)?;
                        self.comb_xyz(&x, &y, &z)
                    } else {
                        Err("unsupported vector/color constructor (e.g. colorspace)".into())
                    }
                }
                _ => Err("unsupported type constructor".into()),
            },
            Expr::Index(target, idx) => {
                let v = self.eval_expr(target, env)?;
                let i = self.eval_expr(idx, env)?;
                let Sig::ConstF(fi) = i else {
                    return Err("dynamic indexing requires OSL runtime".into());
                };
                let c = fi as usize;
                if c >= 3 {
                    return Err("index out of bounds".into());
                }
                Ok(self.sep_xyz(&v)?[c].clone())
            }
            Expr::Comp(target, c) => {
                let v = self.eval_expr(target, env)?;
                Ok(self.sep_xyz(&v)?[*c].clone())
            }
            Expr::Call(name, args) => self.eval_call(name, args, env),
        }
    }

    fn eval_bin(&mut self, op: BinOp, l: Sig, r: Sig) -> Result<Sig, String> {
        match (&l, &r, op) {
            (Sig::Closure(ca), Sig::Closure(cb), BinOp::Add) => Ok(Sig::Closure(ClosureSig::Add(
                Box::new(ca.clone()),
                Box::new(cb.clone()),
            ))),
            (Sig::Closure(c), w, BinOp::Mul) | (w, Sig::Closure(c), BinOp::Mul) => {
                Ok(Sig::Closure(self.scale_closure(c.clone(), w)?))
            }
            (Sig::Closure(_), _, _) | (_, Sig::Closure(_), _) => {
                Err("unsupported closure operator".into())
            }
            _ => {
                let vec = is_vec(&l) || is_vec(&r);
                match op {
                    BinOp::Add => {
                        if vec {
                            self.vmath2("add", &l, &r, false)
                        } else {
                            self.math2("add", &l, &r)
                        }
                    }
                    BinOp::Sub => {
                        if vec {
                            self.vmath2("subtract", &l, &r, false)
                        } else {
                            self.math2("subtract", &l, &r)
                        }
                    }
                    BinOp::Mul => {
                        if vec {
                            self.vmath2("multiply", &l, &r, false)
                        } else {
                            self.math2("multiply", &l, &r)
                        }
                    }
                    BinOp::Div => {
                        if vec {
                            self.vmath2("divide", &l, &r, false)
                        } else {
                            self.math2("divide", &l, &r)
                        }
                    }
                    BinOp::Mod => {
                        if vec {
                            self.vmath2("modulo", &l, &r, false)
                        } else {
                            self.math2("modulo", &l, &r)
                        }
                    }
                    BinOp::Lt => self.math2("less_than", &l, &r),
                    BinOp::Gt => self.math2("greater_than", &l, &r),
                    BinOp::Le => {
                        let gt = self.math2("greater_than", &l, &r)?;
                        self.math2("subtract", &Sig::ConstF(1.0), &gt)
                    }
                    BinOp::Ge => {
                        let lt = self.math2("less_than", &l, &r)?;
                        self.math2("subtract", &Sig::ConstF(1.0), &lt)
                    }
                    BinOp::Eq => {
                        if let (Sig::Str(a), Sig::Str(b)) = (&l, &r) {
                            return Ok(Sig::ConstF(if a == b { 1.0 } else { 0.0 }));
                        }
                        let diff = self.math2("subtract", &l, &r)?;
                        let ad = self.math1("absolute", &diff)?;
                        self.math2("less_than", &ad, &Sig::ConstF(1e-6))
                    }
                    BinOp::Ne => {
                        if let (Sig::Str(a), Sig::Str(b)) = (&l, &r) {
                            return Ok(Sig::ConstF(if a != b { 1.0 } else { 0.0 }));
                        }
                        let eq = self.eval_bin(BinOp::Eq, l, r)?;
                        self.math2("subtract", &Sig::ConstF(1.0), &eq)
                    }
                    BinOp::And => {
                        let a = self.bool01(&l)?;
                        let b = self.bool01(&r)?;
                        self.math2("multiply", &a, &b)
                    }
                    BinOp::Or => {
                        let a = self.bool01(&l)?;
                        let b = self.bool01(&r)?;
                        self.math2("maximum", &a, &b)
                    }
                }
            }
        }
    }

    fn compwise1(&mut self, op: &'static str, a: &Sig) -> Result<Sig, String> {
        if is_vec(a) {
            let [x, y, z] = self.sep_xyz(a)?;
            let rx = self.math1(op, &x)?;
            let ry = self.math1(op, &y)?;
            let rz = self.math1(op, &z)?;
            self.comb_xyz(&rx, &ry, &rz)
        } else {
            self.math1(op, a)
        }
    }

    fn compwise2(&mut self, op: &'static str, a: &Sig, b: &Sig) -> Result<Sig, String> {
        if is_vec(a) || is_vec(b) {
            let [ax, ay, az] = self.sep_xyz(a)?;
            let [bx, by, bz] = self.sep_xyz(b)?;
            let rx = self.math2(op, &ax, &bx)?;
            let ry = self.math2(op, &ay, &by)?;
            let rz = self.math2(op, &az, &bz)?;
            self.comb_xyz(&rx, &ry, &rz)
        } else {
            self.math2(op, a, b)
        }
    }

    fn eval_noise(&mut self, kind: &str, coords: &[Sig]) -> Result<Sig, String> {
        let is_cell = matches!(kind, "cell" | "hash");
        let is_signed = matches!(kind, "snoise" | "perlin");
        let (dim, vec_sig, w_sig) = match coords.len() {
            1 => {
                if is_vec(&coords[0]) {
                    ("3D", Some(coords[0].clone()), None)
                } else {
                    ("1D", None, Some(coords[0].clone()))
                }
            }
            2 => {
                if is_vec(&coords[0]) {
                    ("4D", Some(coords[0].clone()), Some(coords[1].clone()))
                } else {
                    let v = self.comb_xyz(&coords[0], &coords[1], &Sig::ConstF(0.0))?;
                    ("2D", Some(v), None)
                }
            }
            _ => return Err("unsupported noise arity".into()),
        };
        if is_cell {
            let id = self.alloc(
                "white_noise_texture",
                BTreeMap::from([("dimensions", Value::Enum(dim.into()))]),
            );
            if let Some(v) = vec_sig {
                let fv = if kind == "cell" {
                    self.vmath1("floor", &v, false)?
                } else {
                    v
                };
                self.bind_v(id, "vector", &fv)?;
            }
            if let Some(w) = w_sig {
                let fw = if kind == "cell" {
                    self.math1("floor", &w)?
                } else {
                    w
                };
                self.bind_f(id, "w", &fw)?;
            }
            return Ok(Sig::NodeF(id, "value"));
        }
        let id = self.alloc(
            "noise_texture",
            BTreeMap::from([
                ("dimensions", Value::Enum(dim.into())),
                ("scale", Value::F32(1.0)),
                ("detail", Value::F32(0.0)),
                ("roughness", Value::F32(0.5)),
                ("use_normalize", Value::Bool(true)),
            ]),
        );
        if let Some(v) = vec_sig {
            self.bind_v(id, "vector", &v)?;
        }
        if let Some(w) = w_sig {
            self.bind_f(id, "w", &w)?;
        }
        let fac = Sig::NodeF(id, "fac");
        if is_signed {
            let scaled = self.math2("multiply", &fac, &Sig::ConstF(2.0))?;
            self.math2("subtract", &scaled, &Sig::ConstF(1.0))
        } else {
            Ok(fac)
        }
    }

    fn eval_call(
        &mut self,
        name: &str,
        raw_args: &[Expr],
        env: &HashMap<String, Sig>,
    ) -> Result<Sig, String> {
        let mut args = Vec::with_capacity(raw_args.len());
        for a in raw_args {
            args.push(self.eval_expr(a, env)?);
        }
        // User-defined helper function inlining.
        if let Some(func) = self.shader.helpers.get(name) {
            if self.call_depth >= 8 {
                return Err("recursive or deeply nested helper requires OSL runtime".into());
            }
            if func.params.len() != args.len() || func.params.iter().any(|p| p.2) {
                return Err("helper function with output params requires OSL runtime".into());
            }
            let func = func.clone();
            let mut local = HashMap::new();
            for ((ty, pname, _), val) in func.params.iter().zip(args) {
                local.insert(pname.clone(), self.coerce(val, *ty)?);
            }
            self.call_depth += 1;
            let mut ret = None;
            let res = self.exec_block(&func.body, &mut local, &mut ret);
            self.call_depth -= 1;
            res?;
            return if func.ret == OslType::Void {
                Ok(Sig::ConstF(0.0))
            } else {
                ret.ok_or_else(|| format!("helper '{name}' missing return"))
            };
        }

        match (name, args.as_slice()) {
            ("backfacing", []) => Ok(Sig::NodeF(self.geom(), "backfacing")),
            ("sin", [a]) => self.compwise1("sine", a),
            ("cos", [a]) => self.compwise1("cosine", a),
            ("tan", [a]) => self.compwise1("tangent", a),
            ("asin", [a]) => self.compwise1("arcsine", a),
            ("acos", [a]) => self.compwise1("arccosine", a),
            ("atan", [a]) => self.compwise1("arctangent", a),
            ("atan2", [a, b]) => self.compwise2("arctan2", a, b),
            ("sinh", [a]) => self.compwise1("sinh", a),
            ("cosh", [a]) => self.compwise1("cosh", a),
            ("tanh", [a]) => self.compwise1("tanh", a),
            ("abs" | "fabs", [a]) => {
                if is_vec(a) {
                    self.vmath1("absolute", a, false)
                } else {
                    self.math1("absolute", a)
                }
            }
            ("sign", [a]) => self.compwise1("sign", a),
            ("floor", [a]) => {
                if is_vec(a) {
                    self.vmath1("floor", a, false)
                } else {
                    self.math1("floor", a)
                }
            }
            ("ceil", [a]) => {
                if is_vec(a) {
                    self.vmath1("ceil", a, false)
                } else {
                    self.math1("ceil", a)
                }
            }
            ("round", [a]) => self.compwise1("round", a),
            ("trunc", [a]) => self.compwise1("trunc", a),
            ("fract", [a]) => {
                if is_vec(a) {
                    self.vmath1("fraction", a, false)
                } else {
                    self.math1("fraction", a)
                }
            }
            ("sqrt", [a]) => self.compwise1("sqrt", a),
            ("inversesqrt", [a]) => self.compwise1("inversesqrt", a),
            ("exp", [a]) => self.compwise1("exponent", a),
            ("exp2", [a]) => self.compwise2("power", &Sig::ConstF(2.0), a),
            ("log", [a]) => self.compwise2("logarithm", a, &Sig::ConstF(std::f32::consts::E)),
            ("log2", [a]) => self.compwise2("logarithm", a, &Sig::ConstF(2.0)),
            ("log10", [a]) => self.compwise2("logarithm", a, &Sig::ConstF(10.0)),
            ("log", [a, b]) => self.compwise2("logarithm", a, b),
            ("pow", [a, b]) => self.compwise2("power", a, b),
            ("mod", [a, b]) => self.compwise2("floored_modulo", a, b),
            ("fmod", [a, b]) => self.compwise2("modulo", a, b),
            ("min", [a, b]) => {
                if is_vec(a) || is_vec(b) {
                    self.vmath2("minimum", a, b, false)
                } else {
                    self.math2("minimum", a, b)
                }
            }
            ("max", [a, b]) => {
                if is_vec(a) || is_vec(b) {
                    self.vmath2("maximum", a, b, false)
                } else {
                    self.math2("maximum", a, b)
                }
            }
            ("radians", [a]) => self.compwise1("radians", a),
            ("degrees", [a]) => self.compwise1("degrees", a),
            ("hypot", [a, b]) => {
                let a2 = self.math2("multiply", a, a)?;
                let b2 = self.math2("multiply", b, b)?;
                let s = self.math2("add", &a2, &b2)?;
                self.math1("sqrt", &s)
            }
            ("clamp", [x, lo, hi]) => {
                if is_vec(x) || is_vec(lo) || is_vec(hi) {
                    let m = self.vmath2("maximum", x, lo, false)?;
                    self.vmath2("minimum", &m, hi, false)
                } else {
                    let id = self.alloc(
                        "clamp",
                        BTreeMap::from([("clamp_type", Value::Enum("minmax".into()))]),
                    );
                    self.bind_f(id, "value", x)?;
                    self.bind_f(id, "min", lo)?;
                    self.bind_f(id, "max", hi)?;
                    Ok(Sig::NodeF(id, "result"))
                }
            }
            ("mix", [a, b, t]) => self.mix_sig(a, b, t),
            ("step", [edge, x]) => {
                // OSL step(edge, x) = x < edge ? 0 : 1
                let lt = self.math2("less_than", x, edge)?;
                self.math2("subtract", &Sig::ConstF(1.0), &lt)
            }
            ("smoothstep", [e0, e1, x]) => {
                if is_vec(x) {
                    let id = self.alloc(
                        "vector_map_range",
                        BTreeMap::from([
                            ("range_type", Value::Enum("smoothstep".into())),
                            ("use_clamp", Value::Bool(true)),
                            ("to_min", Value::F3([0.0; 3])),
                            ("to_max", Value::F3([1.0; 3])),
                        ]),
                    );
                    self.bind_v(id, "vector", x)?;
                    self.bind_v(id, "from_min", e0)?;
                    self.bind_v(id, "from_max", e1)?;
                    Ok(Sig::NodeV(id, "vector"))
                } else {
                    let id = self.alloc(
                        "map_range",
                        BTreeMap::from([
                            ("range_type", Value::Enum("smoothstep".into())),
                            ("clamp", Value::Bool(true)),
                            ("to_min", Value::F32(0.0)),
                            ("to_max", Value::F32(1.0)),
                        ]),
                    );
                    self.bind_f(id, "value", x)?;
                    self.bind_f(id, "from_min", e0)?;
                    self.bind_f(id, "from_max", e1)?;
                    Ok(Sig::NodeF(id, "result"))
                }
            }
            ("dot", [a, b]) => self.vmath2("dot_product", a, b, true),
            ("cross", [a, b]) => self.vmath2("cross_product", a, b, false),
            ("normalize", [a]) => self.vmath1("normalize", a, false),
            ("length", [a]) => self.vmath1("length", a, true),
            ("distance", [a, b]) => self.vmath2("distance", a, b, true),
            ("reflect", [i, n]) => self.vmath2("reflect", i, n, false),
            ("refract", [i, n, eta]) => {
                let id = self.alloc(
                    "vector_math",
                    BTreeMap::from([("math_type", Value::Enum("refract".into()))]),
                );
                self.bind_v(id, "vector1", i)?;
                self.bind_v(id, "vector2", n)?;
                self.bind_f(id, "scale", eta)?;
                Ok(Sig::NodeV(id, "vector"))
            }
            ("faceforward", [n, i]) => {
                let id = self.alloc(
                    "vector_math",
                    BTreeMap::from([("math_type", Value::Enum("faceforward".into()))]),
                );
                self.bind_v(id, "vector1", n)?;
                self.bind_v(id, "vector2", i)?;
                self.bind_v(id, "vector3", n)?;
                Ok(Sig::NodeV(id, "vector"))
            }
            ("faceforward", [n, i, nref]) => {
                let id = self.alloc(
                    "vector_math",
                    BTreeMap::from([("math_type", Value::Enum("faceforward".into()))]),
                );
                self.bind_v(id, "vector1", n)?;
                self.bind_v(id, "vector2", i)?;
                self.bind_v(id, "vector3", nref)?;
                Ok(Sig::NodeV(id, "vector"))
            }
            // Noise builtins
            ("noise", [Sig::Str(kind), rest @ ..]) => self.eval_noise(kind, rest),
            ("noise", rest) if !rest.is_empty() => self.eval_noise("uperlin", rest),
            ("snoise", rest) if !rest.is_empty() => self.eval_noise("snoise", rest),
            ("cellnoise", rest) if !rest.is_empty() => self.eval_noise("cell", rest),
            ("hashnoise", rest) if !rest.is_empty() => self.eval_noise("hash", rest),
            ("pnoise", [Sig::Str(kind), p, period]) => {
                let wp = self.wrap_period(p, period)?;
                self.eval_noise(kind, &[wp])
            }
            ("pnoise", [p, period]) => {
                let wp = self.wrap_period(p, period)?;
                self.eval_noise("uperlin", &[wp])
            }
            // Closures
            ("diffuse", [n]) => Ok(Sig::Closure(ClosureSig::Diffuse {
                weight: Box::new(Sig::ConstV([1.0; 3])),
                normal: Some(Box::new(n.clone())),
                roughness: Box::new(Sig::ConstF(0.0)),
            })),
            ("oren_nayar", [n, sigma]) => Ok(Sig::Closure(ClosureSig::Diffuse {
                weight: Box::new(Sig::ConstV([1.0; 3])),
                normal: Some(Box::new(n.clone())),
                roughness: Box::new(sigma.clone()),
            })),
            ("oren_nayar_diffuse_bsdf", [n, col, sigma]) => Ok(Sig::Closure(ClosureSig::Diffuse {
                weight: Box::new(col.clone()),
                normal: Some(Box::new(n.clone())),
                roughness: Box::new(sigma.clone()),
            })),
            ("reflection", [n]) => Ok(Sig::Closure(ClosureSig::Glossy {
                weight: Box::new(Sig::ConstV([1.0; 3])),
                normal: Some(Box::new(n.clone())),
                roughness: Box::new(Sig::ConstF(0.0)),
                dist: "ggx",
            })),
            ("refraction", [n, eta]) => Ok(Sig::Closure(ClosureSig::Refraction {
                weight: Box::new(Sig::ConstV([1.0; 3])),
                normal: Some(Box::new(n.clone())),
                roughness: Box::new(Sig::ConstF(0.0)),
                ior: Box::new(eta.clone()),
                dist: "ggx",
            })),
            ("microfacet_ggx", [n, alpha]) | ("glossy", [n, alpha]) => {
                let rough = self.math1("sqrt", alpha)?;
                Ok(Sig::Closure(ClosureSig::Glossy {
                    weight: Box::new(Sig::ConstV([1.0; 3])),
                    normal: Some(Box::new(n.clone())),
                    roughness: Box::new(rough),
                    dist: "ggx",
                }))
            }
            ("microfacet_beckmann", [n, alpha]) => {
                let rough = self.math1("sqrt", alpha)?;
                Ok(Sig::Closure(ClosureSig::Glossy {
                    weight: Box::new(Sig::ConstV([1.0; 3])),
                    normal: Some(Box::new(n.clone())),
                    roughness: Box::new(rough),
                    dist: "beckmann",
                }))
            }
            ("microfacet", [Sig::Str(dist), n, alpha, eta, refract]) => {
                let d = if dist.contains("beckmann") {
                    "beckmann"
                } else {
                    "ggx"
                };
                let rough = self.math1("sqrt", alpha)?;
                let is_refract = matches!(refract, Sig::ConstF(v) if *v != 0.0);
                if is_refract {
                    Ok(Sig::Closure(ClosureSig::Refraction {
                        weight: Box::new(Sig::ConstV([1.0; 3])),
                        normal: Some(Box::new(n.clone())),
                        roughness: Box::new(rough),
                        ior: Box::new(eta.clone()),
                        dist: d,
                    }))
                } else {
                    Ok(Sig::Closure(ClosureSig::Glossy {
                        weight: Box::new(Sig::ConstV([1.0; 3])),
                        normal: Some(Box::new(n.clone())),
                        roughness: Box::new(rough),
                        dist: d,
                    }))
                }
            }
            ("emission", []) => Ok(Sig::Closure(ClosureSig::Emission {
                color: Box::new(Sig::ConstV([1.0; 3])),
                strength: Box::new(Sig::ConstF(1.0)),
            })),
            ("background", []) => Ok(Sig::Closure(ClosureSig::Background {
                color: Box::new(Sig::ConstV([1.0; 3])),
                strength: Box::new(Sig::ConstF(1.0)),
            })),
            ("transparent", []) => Ok(Sig::Closure(ClosureSig::Transparent {
                weight: Box::new(Sig::ConstV([1.0; 3])),
            })),
            ("translucent", [n]) => Ok(Sig::Closure(ClosureSig::Translucent {
                weight: Box::new(Sig::ConstV([1.0; 3])),
                normal: Some(Box::new(n.clone())),
            })),
            _ => Err(format!("OSL function '{name}' requires OSL runtime")),
        }
    }

    fn wrap_period(&mut self, p: &Sig, period: &Sig) -> Result<Sig, String> {
        if is_vec(p) || is_vec(period) {
            let id = self.alloc(
                "vector_math",
                BTreeMap::from([
                    ("math_type", Value::Enum("wrap".into())),
                    ("vector3", Value::F3([0.0; 3])),
                ]),
            );
            self.bind_v(id, "vector1", p)?;
            self.bind_v(id, "vector2", period)?;
            Ok(Sig::NodeV(id, "vector"))
        } else {
            self.math2("floored_modulo", p, period)
        }
    }
}

fn as_const_v(s: &Sig) -> Option<[f32; 3]> {
    match s {
        Sig::ConstV(v) => Some(*v),
        Sig::ConstF(v) => Some([*v; 3]),
        _ => None,
    }
}

fn fold_math1(op: &str, x: f32) -> Option<f32> {
    let r = match op {
        "absolute" => x.abs(),
        "floor" => x.floor(),
        "ceil" => x.ceil(),
        "round" => x.round(),
        "trunc" => x.trunc(),
        "fraction" => x - x.floor(),
        "sqrt" if x >= 0.0 => x.sqrt(),
        "sine" => x.sin(),
        "cosine" => x.cos(),
        "tangent" => x.tan(),
        "radians" => x.to_radians(),
        "degrees" => x.to_degrees(),
        "exponent" => x.exp(),
        _ => return None,
    };
    r.is_finite().then_some(r)
}

fn fold_math2(op: &str, x: f32, y: f32) -> Option<f32> {
    let r = match op {
        "add" => x + y,
        "subtract" => x - y,
        "multiply" => x * y,
        "divide" => {
            if y == 0.0 {
                0.0
            } else {
                x / y
            }
        }
        "minimum" => x.min(y),
        "maximum" => x.max(y),
        "less_than" => {
            if x < y {
                1.0
            } else {
                0.0
            }
        }
        "greater_than" => {
            if x > y {
                1.0
            } else {
                0.0
            }
        }
        "power" => x.powf(y),
        _ => return None,
    };
    r.is_finite().then_some(r)
}

fn fold_vmath2(op: &str, x: [f32; 3], y: [f32; 3]) -> Option<Sig> {
    match op {
        "add" => Some(Sig::ConstV([x[0] + y[0], x[1] + y[1], x[2] + y[2]])),
        "subtract" => Some(Sig::ConstV([x[0] - y[0], x[1] - y[1], x[2] - y[2]])),
        "multiply" => Some(Sig::ConstV([x[0] * y[0], x[1] * y[1], x[2] * y[2]])),
        "dot_product" => Some(Sig::ConstF(x[0] * y[0] + x[1] * y[1] + x[2] * y[2])),
        _ => None,
    }
}
