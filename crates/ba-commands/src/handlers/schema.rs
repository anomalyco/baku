//! Rust-cached RNA / operator / node-socket search oracle (`schema.search`, `schema.describe`).
//!
//! The oracle index, tokenising, ranking, kind detection, suggestions, caching and
//! payload assembly are pure Rust. Blender exposes no C enumeration for the RNA,
//! operator and node-socket registries, so `adapter_introspect` asks the C ABI
//! (`ba_oracle_introspect_json`) for the raw facts only; every agent-visible decision
//! is made here, and no Python is involved.

use crate::{CommandContext, HandlerRegistry};
use ba_protocol::{CommandError, ErrorCode};
use blender_sys::BlenderEngine;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const KIND_STRUCT: &str = "struct";
const KIND_OPERATOR: &str = "operator";
const KIND_SHADER_NODE: &str = "shader_node";
const KIND_GEOMETRY_NODE: &str = "geometry_node";
const KIND_COMPOSITOR_NODE: &str = "compositor_node";
const KIND_FUNCTION_NODE: &str = "function_node";
const KIND_MODIFIER: &str = "modifier";
const KIND_CONSTRAINT: &str = "constraint";

const ALL_KINDS: [&str; 8] = [
    KIND_STRUCT,
    KIND_OPERATOR,
    KIND_SHADER_NODE,
    KIND_GEOMETRY_NODE,
    KIND_COMPOSITOR_NODE,
    KIND_FUNCTION_NODE,
    KIND_MODIFIER,
    KIND_CONSTRAINT,
];
const NODE_KINDS: [&str; 4] = [
    KIND_SHADER_NODE,
    KIND_GEOMETRY_NODE,
    KIND_COMPOSITOR_NODE,
    KIND_FUNCTION_NODE,
];

const DESCRIPTION_PREVIEW: usize = 240;
const SOCKET_PREVIEW: usize = 8;
const INDEX_TIMEOUT_MS: i64 = 180_000;
const DESCRIBE_TIMEOUT_MS: i64 = 120_000;

fn adapter_introspect(
    engine: &BlenderEngine,
    request: Value,
    _timeout_ms: i64,
) -> Result<Value, CommandError> {
    let raw = engine
        .oracle_introspect_json(&request.to_string())
        .map_err(crate::handlers::session::map_shim_err)?;
    serde_json::from_str(&raw).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("Invalid JSON from ba_oracle_introspect_json: {e}"),
        )
    })
}

fn is_node_kind(kind: &str) -> bool {
    NODE_KINDS.contains(&kind)
}

fn node_kind_static(kind: &str) -> &'static str {
    match kind {
        KIND_SHADER_NODE => KIND_SHADER_NODE,
        KIND_GEOMETRY_NODE => KIND_GEOMETRY_NODE,
        KIND_COMPOSITOR_NODE => KIND_COMPOSITOR_NODE,
        KIND_FUNCTION_NODE => KIND_FUNCTION_NODE,
        _ => KIND_STRUCT,
    }
}

fn kind_from_node(raw: &RawNode) -> &'static str {
    node_kind_static(&raw.kind)
}

#[derive(Debug, Clone, Deserialize)]
struct RawStruct {
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
}

#[derive(Debug, Clone, Deserialize)]
struct RawOperator {
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    headless_safe: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct RawNode {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    inputs: Vec<String>,
    #[serde(default)]
    outputs: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawIndex {
    #[serde(default)]
    blender_version: String,
    #[serde(default)]
    structs: BTreeMap<String, RawStruct>,
    #[serde(default)]
    operators: BTreeMap<String, RawOperator>,
    #[serde(default)]
    nodes: BTreeMap<String, RawNode>,
    #[serde(default)]
    modifiers: Vec<String>,
    #[serde(default)]
    constraints: Vec<String>,
}

#[derive(Debug)]
struct Entry {
    kind: &'static str,
    id: String,
    name: String,
    description: String,
    id_lower: String,
    name_lower: String,
    haystack: String,
    headless_safe: Option<bool>,
    inputs: Vec<String>,
    outputs: Vec<String>,
}

#[derive(Debug)]
struct OracleIndex {
    blender_version: String,
    entries: Vec<Entry>,
    operators: BTreeMap<String, RawOperator>,
    nodes: BTreeMap<String, RawNode>,
    structs: BTreeMap<String, RawStruct>,
    modifiers: BTreeSet<String>,
    constraints: BTreeSet<String>,
    postings: HashMap<u32, Vec<u32>>,
}

/// Whether a ba-bl-ops operator exists in this build. Every one of them is reached through
/// bpy.ops, and bpy.ops (the dispatcher, its host bodies and the JavaScript runtime) is compiled
/// only with the "script" feature, so a build without it has no bl_ops operator to advertise.
#[cfg(feature = "script")]
fn native_operator_available(spec: &ba_bl_ops::OpSpec) -> bool {
    match spec.dispatch {
        ba_bl_ops::OpDispatch::Host => true,
        ba_bl_ops::OpDispatch::Js => true,
    }
}

fn trigram_key(window: &[u8]) -> u32 {
    ((window[0] as u32) << 16) | ((window[1] as u32) << 8) | window[2] as u32
}

impl OracleIndex {
    fn new(raw: RawIndex) -> Self {
        // Only a "script" build rewrites the raw operator entries (it merges the native table's
        // poll facts into them); every other build keeps the introspection as it came.
        #[cfg(feature = "script")]
        let mut raw = raw;
        let modifiers: BTreeSet<String> = raw.modifiers.iter().cloned().collect();
        let constraints: BTreeSet<String> = raw.constraints.iter().cloned().collect();
        let mut entries = Vec::with_capacity(raw.structs.len() + raw.operators.len());

        for (id, info) in &raw.structs {
            let kind = if let Some(node) = raw.nodes.get(id) {
                kind_from_node(node)
            } else if modifiers.contains(id) {
                KIND_MODIFIER
            } else if constraints.contains(id) {
                KIND_CONSTRAINT
            } else {
                KIND_STRUCT
            };
            let (inputs, outputs) = raw
                .nodes
                .get(id)
                .map(|node| (node.inputs.clone(), node.outputs.clone()))
                .unwrap_or_default();
            entries.push(Entry {
                kind,
                id: id.clone(),
                name: info.name.clone(),
                description: info.description.clone(),
                id_lower: id.to_lowercase(),
                name_lower: info.name.to_lowercase(),
                haystack: format!("{} {} {}", id, info.name, info.description).to_lowercase(),
                headless_safe: None,
                inputs,
                outputs,
            });
        }
        for (id, info) in &raw.operators {
            entries.push(Entry {
                kind: KIND_OPERATOR,
                id: id.clone(),
                name: info.name.clone(),
                description: info.description.clone(),
                id_lower: id.to_lowercase(),
                name_lower: info.name.to_lowercase(),
                haystack: format!("{} {} {}", id, info.name, info.description).to_lowercase(),
                headless_safe: Some(info.headless_safe),
                inputs: Vec::new(),
                outputs: Vec::new(),
            });
        }

        // The native operators (crates/ba-bl-ops) are part of the oracle on a build without
        // Python too, but they exist only where bpy.ops does: the table, the JavaScript runtime
        // and the host bodies all live behind the "script" feature. A --no-default-features build
        // advertises none of them, JS and host-dispatched alike, because nothing there can run
        // one; listing them would promise an operator that is not compiled in.
        #[cfg(feature = "script")]
        for spec in ba_bl_ops::all_specs() {
            if !native_operator_available(spec) {
                continue;
            }
            // Whether it runs headlessly is the table's own context requirement: a screen pointer
            // only a caller's context override supplies, or a GUI editor, is not headless-safe;
            // everything else runs once its context is there (schema.describe names what the live
            // session still lacks, or which override it takes, in poll_error).
            let headless_safe = spec.context_requirement.headless();
            match entries
                .iter_mut()
                .find(|entry| entry.kind == KIND_OPERATOR && entry.id == spec.id)
            {
                Some(entry) => entry.headless_safe = Some(headless_safe),
                None => entries.push(Entry {
                    kind: KIND_OPERATOR,
                    id: spec.id.to_string(),
                    name: spec.label.to_string(),
                    description: spec.description.to_string(),
                    id_lower: spec.id.to_lowercase(),
                    name_lower: spec.label.to_lowercase(),
                    haystack: format!("{} {} {}", spec.id, spec.label, spec.description)
                        .to_lowercase(),
                    headless_safe: Some(headless_safe),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                }),
            }
            raw.operators
                .entry(spec.id.to_string())
                .and_modify(|operator| operator.headless_safe = headless_safe)
                .or_insert(RawOperator {
                    name: spec.label.to_string(),
                    description: spec.description.to_string(),
                    headless_safe,
                });
        }

        let mut postings: HashMap<u32, Vec<u32>> = HashMap::new();
        for (idx, entry) in entries.iter().enumerate() {
            let bytes = entry.haystack.as_bytes();
            if bytes.len() < 3 {
                continue;
            }
            for window in bytes.windows(3) {
                postings
                    .entry(trigram_key(window))
                    .or_default()
                    .push(idx as u32);
            }
        }

        Self {
            blender_version: raw.blender_version,
            entries,
            operators: raw.operators,
            nodes: raw.nodes,
            structs: raw.structs,
            modifiers,
            constraints,
            postings,
        }
    }

    fn candidates(&self, tokens: &[String]) -> Vec<u32> {
        let mut smallest: Option<&Vec<u32>> = None;
        let mut used_postings = false;
        for token in tokens {
            let bytes = token.as_bytes();
            if bytes.len() < 3 {
                continue;
            }
            for window in bytes.windows(3) {
                let Some(list) = self.postings.get(&trigram_key(window)) else {
                    return Vec::new();
                };
                used_postings = true;
                if smallest.is_none_or(|current| list.len() < current.len()) {
                    smallest = Some(list);
                }
            }
        }
        match (used_postings, smallest) {
            (true, Some(list)) => list.clone(),
            _ => (0..self.entries.len() as u32).collect(),
        }
    }

    fn search(
        &self,
        tokens: &[String],
        category: &str,
        headless_only: bool,
        limit: usize,
    ) -> (usize, Vec<Value>) {
        let query_lower = tokens.join(" ");
        let candidates = self.candidates(tokens);
        let mut ranked: Vec<(f64, &Entry)> = Vec::new();
        for idx in candidates {
            let entry = &self.entries[idx as usize];
            if category != "all" && entry.kind != category {
                continue;
            }
            if headless_only && entry.kind == KIND_OPERATOR && entry.headless_safe != Some(true) {
                continue;
            }
            if let Some(score) = score_entry(entry, &query_lower, tokens) {
                ranked.push((score, entry));
            }
        }
        ranked.sort_by(|(sa, a), (sb, b)| {
            sb.partial_cmp(sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.id.len().cmp(&b.id.len()))
                .then_with(|| a.id.cmp(&b.id))
        });
        let total = ranked.len();
        let items = ranked
            .into_iter()
            .take(limit)
            .map(|(_, entry)| search_item(entry))
            .collect();
        (total, items)
    }
}

fn score_entry(entry: &Entry, query_lower: &str, tokens: &[String]) -> Option<f64> {
    if !tokens.iter().all(|token| entry.haystack.contains(token)) {
        return None;
    }
    let identifier = entry.id_lower.as_str();
    let name = entry.name_lower.as_str();
    let mut score = if identifier == query_lower {
        1000.0
    } else if identifier.starts_with(query_lower) {
        850.0
    } else if name == query_lower {
        800.0
    } else if name.starts_with(query_lower) {
        720.0
    } else if identifier.contains(query_lower) {
        600.0
    } else if name.contains(query_lower) {
        520.0
    } else {
        260.0
    };
    for token in tokens {
        if identifier == token || identifier.ends_with(&format!(".{}", token)) {
            score += 60.0;
        } else if identifier.starts_with(token) {
            score += 45.0;
        } else if identifier.contains(token) {
            score += 15.0;
        }
        if name.starts_with(token) {
            score += 30.0;
        } else if name.contains(token) {
            score += 12.0;
        }
    }
    Some(score - identifier.len() as f64 * 0.01)
}

fn description_preview(description: &str) -> String {
    if description.chars().count() <= DESCRIPTION_PREVIEW {
        return description.to_string();
    }
    let mut out: String = description.chars().take(DESCRIPTION_PREVIEW - 3).collect();
    out.truncate(out.trim_end().len());
    out.push_str("...");
    out
}

fn search_item(entry: &Entry) -> Value {
    let mut item = json!({
        "kind": entry.kind,
        "id": entry.id,
        "name": entry.name,
        "description": description_preview(&entry.description),
    });
    if entry.kind == KIND_OPERATOR {
        item["headless_safe"] = json!(entry.headless_safe.unwrap_or(false));
    } else if is_node_kind(entry.kind) {
        item["sockets_preview"] = json!({
            "inputs": entry.inputs.iter().take(SOCKET_PREVIEW).cloned().collect::<Vec<_>>(),
            "outputs": entry.outputs.iter().take(SOCKET_PREVIEW).cloned().collect::<Vec<_>>(),
        });
    }
    item
}

fn tokenize(query: &str) -> Vec<String> {
    query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_lowercase)
        .collect()
}

struct OracleCache {
    index: Option<Arc<OracleIndex>>,
    describes: HashMap<String, Value>,
}

fn cache() -> &'static Mutex<OracleCache> {
    static CACHE: OnceLock<Mutex<OracleCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(OracleCache {
            index: None,
            describes: HashMap::new(),
        })
    })
}

fn lock_cache() -> std::sync::MutexGuard<'static, OracleCache> {
    cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn load_index(ctx: &mut CommandContext<'_>) -> Result<(Arc<OracleIndex>, f64, bool), CommandError> {
    if let Some(index) = lock_cache().index.clone() {
        return Ok((index, 0.0, true));
    }
    let started = Instant::now();
    let raw = adapter_introspect(ctx.engine, json!({"op": "index"}), INDEX_TIMEOUT_MS)?;
    let parsed: RawIndex = serde_json::from_value(raw).map_err(|e| {
        CommandError::new(
            ErrorCode::InternalError,
            format!("schema introspection returned an unexpected shape: {}", e),
        )
        .with_details(json!({"shim": "ba_schema_introspect_json"}))
    })?;
    let build_ms = started.elapsed().as_secs_f64() * 1000.0;
    let index = Arc::new(OracleIndex::new(parsed));
    lock_cache().index = Some(index.clone());
    ctx.state.oracle_cache = Some(json!({
        "built": true,
        "blender_version": index.blender_version,
        "build_ms": (build_ms * 1000.0).round() / 1000.0,
        "entries": index.entries.len(),
        "operators": index.operators.len(),
        "nodes": index.nodes.len(),
        "structs": index.structs.len(),
        "modifiers": index.modifiers.len(),
        "constraints": index.constraints.len(),
    }));
    Ok((index, build_ms, false))
}

/// schema.search `limit`: 1..=100, default 20.
pub(crate) fn search_limit(params: &Value) -> Result<usize, CommandError> {
    match params.get("limit") {
        None | Some(Value::Null) => Ok(20),
        Some(value) => match value.as_u64() {
            Some(n) if (1..=100).contains(&n) => Ok(n as usize),
            _ => Err(CommandError::new(
                ErrorCode::ValidationError,
                "limit must be an integer between 1 and 100",
            )
            .with_hint("Start with the default 20; raise it only when you need a broader survey.")),
        },
    }
}

pub fn handle_search(ctx: &mut CommandContext<'_>, params: &Value) -> Result<Value, CommandError> {
    let query = params.get("query").and_then(Value::as_str).unwrap_or("");
    let tokens = tokenize(query);
    if tokens.is_empty() {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "query must contain at least one letter or digit",
        )
        .with_hint("Example: {\"query\": \"Principled\"} or {\"query\": \"displace\", \"category\": \"modifier\"}."));
    }
    let category = params
        .get("category")
        .and_then(Value::as_str)
        .unwrap_or("all");
    if category != "all" && !ALL_KINDS.contains(&category) {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            format!("Unknown category '{}'", category),
        )
        .with_hint(format!("Use one of: all, {}", ALL_KINDS.join(", "))));
    }
    let headless_only = params
        .get("headless_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let limit = search_limit(params)?;

    let (index, build_ms, cached) = load_index(ctx)?;
    let (total_matches, items) = index.search(&tokens, category, headless_only, limit);
    Ok(json!({
        "query": query,
        "category": category,
        "total_matches": total_matches,
        "index_build_ms": (build_ms * 1000.0).round() / 1000.0,
        "index_cached": cached,
        "blender_version": index.blender_version,
        "items": items,
    }))
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn pool_for<'a>(index: &'a OracleIndex, kind: Option<&str>) -> Vec<(&'a str, &'static str)> {
    let mut pool = Vec::new();
    match kind {
        Some(KIND_OPERATOR) => {
            pool.extend(
                index
                    .operators
                    .keys()
                    .map(|id| (id.as_str(), KIND_OPERATOR)),
            );
        }
        Some(node_kind) if is_node_kind(node_kind) => {
            pool.extend(
                index
                    .nodes
                    .iter()
                    .filter(|(_, node)| node.kind == node_kind)
                    .map(|(id, _)| (id.as_str(), node_kind_static(node_kind))),
            );
        }
        Some(KIND_MODIFIER) => {
            pool.extend(
                index
                    .modifiers
                    .iter()
                    .map(|id| (id.as_str(), KIND_MODIFIER)),
            );
        }
        Some(KIND_CONSTRAINT) => {
            pool.extend(
                index
                    .constraints
                    .iter()
                    .map(|id| (id.as_str(), KIND_CONSTRAINT)),
            );
        }
        Some(KIND_STRUCT) => {
            pool.extend(index.structs.keys().map(|id| (id.as_str(), KIND_STRUCT)));
        }
        _ => {
            pool.extend(
                index
                    .operators
                    .keys()
                    .map(|id| (id.as_str(), KIND_OPERATOR)),
            );
            pool.extend(
                index
                    .nodes
                    .iter()
                    .map(|(id, node)| (id.as_str(), kind_from_node(node))),
            );
            pool.extend(
                index
                    .modifiers
                    .iter()
                    .map(|id| (id.as_str(), KIND_MODIFIER)),
            );
            pool.extend(
                index
                    .constraints
                    .iter()
                    .map(|id| (id.as_str(), KIND_CONSTRAINT)),
            );
            pool.extend(index.structs.keys().map(|id| (id.as_str(), KIND_STRUCT)));
        }
    }
    pool
}

fn resolve(
    index: &OracleIndex,
    identifier: &str,
    kind: Option<&str>,
) -> Option<(String, &'static str)> {
    let pool = pool_for(index, kind);
    if let Some((id, resolved_kind)) = pool.iter().find(|(id, _)| *id == identifier) {
        return Some(((*id).to_string(), *resolved_kind));
    }
    let lowered = identifier.to_lowercase();
    let mut matches: Vec<(&str, &'static str)> = pool
        .into_iter()
        .filter(|(id, _)| id.to_lowercase() == lowered)
        .collect();
    matches.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(b.0)));
    matches
        .first()
        .map(|(id, resolved_kind)| ((*id).to_string(), *resolved_kind))
}

fn suggestions(index: &OracleIndex, identifier: &str, kind: Option<&str>) -> Vec<String> {
    let pool = pool_for(index, kind);
    let lowered = identifier.to_lowercase();
    let threshold = (identifier.chars().count() / 2).max(3);
    let mut scored: Vec<(usize, &str)> = Vec::new();
    for (id, _) in pool {
        let candidate = id.to_lowercase();
        let distance = if candidate == lowered {
            0
        } else if candidate.contains(&lowered) || lowered.contains(&candidate) {
            1
        } else {
            levenshtein(&lowered, &candidate)
        };
        if distance <= threshold {
            scored.push((distance, id));
        }
    }
    scored.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.len().cmp(&b.1.len()))
            .then_with(|| a.1.cmp(b.1))
    });
    scored
        .into_iter()
        .take(8)
        .map(|(_, id)| id.to_string())
        .collect()
}

fn not_found(index: &OracleIndex, identifier: &str, kind: Option<&str>) -> CommandError {
    let detected = resolve(index, identifier, None).map(|(_, resolved)| resolved);
    let suggestions = suggestions(index, identifier, kind);
    let mut error = CommandError::new(
        ErrorCode::NotFound,
        format!("No {} named '{}'", kind.unwrap_or("API item"), identifier),
    )
    .with_hint("Call schema.search first to discover exact identifiers, then schema.describe.")
    .with_details(json!({
        "id": identifier,
        "kind": kind,
        "detected_kind": detected,
        "suggestions": suggestions,
    }));
    if let Some(detected) = detected {
        error.message = format!(
            "No {} named '{}' (it exists as a {})",
            kind.unwrap_or("API item"),
            identifier,
            detected
        );
    }
    error
}

fn text(raw: &Value, key: &str) -> String {
    raw.get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn flag(raw: &Value, key: &str) -> bool {
    raw.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn nullable(raw: &Value, key: &str) -> Value {
    raw.get(key).cloned().unwrap_or(Value::Null)
}

fn assemble_property(raw: &Value) -> Value {
    let mut out = json!({
        "name": text(raw, "name"),
        "type": text(raw, "type"),
        "subtype": text(raw, "subtype"),
        "description": text(raw, "description"),
        "readonly": flag(raw, "readonly"),
        "animatable": flag(raw, "animatable"),
        "required": flag(raw, "required"),
        "inherited_from": nullable(raw, "inherited_from"),
    });
    for key in [
        "hard_min",
        "hard_max",
        "soft_min",
        "soft_max",
        "enum",
        "default",
        "fixed_type",
    ] {
        if let Some(value) = raw.get(key) {
            out[key] = value.clone();
        }
    }
    if let Some(length) = raw.get("array_length").and_then(Value::as_u64)
        && length > 1
    {
        out["array_length"] = json!(length);
    }
    out
}

fn assemble_function(raw: &Value) -> Value {
    let parameters: Vec<Value> = raw
        .get("parameters")
        .and_then(Value::as_array)
        .map(|parameters| {
            parameters
                .iter()
                .map(|parameter| {
                    json!({
                        "name": text(parameter, "name"),
                        "type": text(parameter, "type"),
                        "required": flag(parameter, "required"),
                        "output": flag(parameter, "output"),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    json!({
        "name": text(raw, "name"),
        "description": text(raw, "description"),
        "parameters": parameters,
    })
}

fn assemble_socket(raw: &Value) -> Value {
    let mut out = json!({
        "name": text(raw, "name"),
        "identifier": text(raw, "identifier"),
        "type": text(raw, "type"),
    });
    for key in [
        "default_value",
        "is_multi_input",
        "enabled",
        "is_unavailable",
    ] {
        if let Some(value) = raw.get(key) {
            out[key] = value.clone();
        }
    }
    out
}

fn struct_payload(raw: &Value, kind: &str) -> Value {
    let properties: Vec<Value> = raw
        .get("properties")
        .and_then(Value::as_array)
        .map(|properties| properties.iter().map(assemble_property).collect())
        .unwrap_or_default();
    let functions: Vec<Value> = raw
        .get("functions")
        .and_then(Value::as_array)
        .map(|functions| functions.iter().map(assemble_function).collect())
        .unwrap_or_default();
    json!({
        "kind": kind,
        "id": text(raw, "id"),
        "name": text(raw, "name"),
        "description": text(raw, "description"),
        "blender_version": text(raw, "blender_version"),
        "base": nullable(raw, "base"),
        "properties": properties,
        "functions": functions,
    })
}

/// A native operator's default, as the operator table holds it.
#[cfg(feature = "script")]
fn native_default(value: &ba_bl_ops::PropDefault) -> Value {
    use ba_bl_ops::PropDefault;
    match value {
        PropDefault::Bool(value) => json!(value),
        PropDefault::Int(value) => json!(value),
        PropDefault::Float(value) => json!(value),
        PropDefault::Str(value) => json!(value),
        PropDefault::Flags(values) => json!(values.to_vec()),
        PropDefault::Ints(values) => json!(values),
        PropDefault::Floats(values) => json!(values),
        PropDefault::Bools(values) => json!(values),
        PropDefault::Strs(values) => json!(values),
    }
}

/// What this headless session offers the operators whose poll() needs a context. Every field
/// is read through the live RNA; `None` means "not read" and answers "cannot tell", never a
/// made-up failure.
#[cfg(feature = "script")]
struct LiveContext {
    active_name: Option<String>,
    active_type: Option<String>,
    active_mode: Option<String>,
    can_switch_mode: bool,
    selected: Option<usize>,
    sequence_editor: Option<bool>,
    active_strip: Option<bool>,
    world: Option<bool>,
    editable_scene: Option<bool>,
    constraint: Option<bool>,
    uv_layers: Option<bool>,
    rigid_body: Option<bool>,
    selection_sets: Option<usize>,
    active_selection_set: Option<i64>,
    freestyle_lineset: Option<bool>,
}

#[cfg(feature = "script")]
fn rna_value(engine: &BlenderEngine, path: &str) -> Option<Value> {
    crate::handlers::scene::rna_opt(engine, path)
}

#[cfg(feature = "script")]
fn rna_bool(engine: &BlenderEngine, path: &str) -> Option<bool> {
    rna_value(engine, path).and_then(|value| value.as_bool())
}

#[cfg(feature = "script")]
fn rna_names(engine: &BlenderEngine, path: &str) -> Option<Vec<String>> {
    rna_value(engine, path).and_then(|value| {
        value.as_array().map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
    })
}

#[cfg(feature = "script")]
fn rna_pointer_present(engine: &BlenderEngine, path: &str) -> Option<bool> {
    rna_value(engine, path).map(|value| !value.is_null())
}

#[cfg(feature = "script")]
impl LiveContext {
    /// The session's context, read now. A value the RNA does not answer stays `None`.
    fn read(engine: &BlenderEngine) -> Self {
        let mut context = Self {
            active_name: None,
            active_type: None,
            active_mode: None,
            can_switch_mode: false,
            selected: None,
            sequence_editor: None,
            active_strip: None,
            world: None,
            editable_scene: None,
            constraint: None,
            uv_layers: None,
            rigid_body: None,
            selection_sets: None,
            active_selection_set: None,
            freestyle_lineset: None,
        };
        context.editable_scene = rna_bool(engine, "scene.is_editable");
        context.world = rna_pointer_present(engine, "scene.world");
        context.sequence_editor = rna_pointer_present(engine, "scene.sequence_editor");
        context.active_strip = rna_pointer_present(engine, "scene.sequence_editor.active_strip");
        // The session's view layer is the first one, as context.view_layer is in a background
        // session (the same path script.rs polls the active object through).
        const LAYER: &str = "scene.view_layers[0]";
        context.freestyle_lineset = rna_pointer_present(
            engine,
            &format!("{LAYER}.freestyle_settings.linesets.active"),
        );
        context.selected =
            rna_names(engine, &format!("{LAYER}.objects.selected")).map(|names| names.len());
        let active = rna_value(engine, &format!("{LAYER}.objects.active"))
            .and_then(|value| value.as_str().map(str::to_string));
        if let Some(active) = active {
            let key = crate::handlers::scene::rna_key(&active);
            context.active_type = rna_value(engine, &format!("scene.{key}.type"))
                .and_then(|value| value.as_str().map(str::to_string));
            context.active_mode = rna_value(engine, &format!("scene.{key}.mode"))
                .and_then(|value| value.as_str().map(str::to_string));
            context.can_switch_mode = context
                .active_mode
                .as_deref()
                .is_some_and(super::asset::switchable)
                && engine.op_poll("object.mode_set").unwrap_or(false);
            context.constraint =
                rna_pointer_present(engine, &format!("scene.{key}.constraints.active"));
            context.rigid_body = rna_pointer_present(engine, &format!("scene.{key}.rigid_body"));
            context.uv_layers = rna_names(engine, &format!("scene.{key}.data.uv_layers"))
                .map(|names| !names.is_empty());
            context.selection_sets =
                rna_names(engine, &format!("scene.{key}.selection_sets")).map(|names| names.len());
            context.active_selection_set =
                rna_value(engine, &format!("scene.{key}.active_selection_set"))
                    .and_then(|value| value.as_i64());
            context.active_name = Some(active);
        }
        context
    }

    /// The session as a poll_error names it.
    fn summary(&self) -> String {
        let active = match (&self.active_name, &self.active_type, &self.active_mode) {
            (Some(name), Some(kind), Some(mode)) => {
                format!("the active object '{name}' is a {kind} in {mode} mode")
            }
            (Some(name), _, _) => format!("the active object is '{name}'"),
            _ => "the session has no active object".to_string(),
        };
        let selected = match self.selected {
            Some(0) | None => String::new(),
            Some(count) => format!(", {count} object(s) selected"),
        };
        format!("{active}{selected}")
    }

    fn pose_mode(&self) -> Option<bool> {
        match (self.active_type.as_deref(), self.active_mode.as_deref()) {
            (Some("ARMATURE"), Some("POSE")) => Some(true),
            (Some(_), Some(_)) => Some(false),
            _ => None,
        }
    }

    fn active_is(&self, kind: &str) -> Option<bool> {
        self.active_type.as_deref().map(|found| found == kind)
    }

    fn mode_is(&self, mode: &str) -> Option<bool> {
        self.active_mode.as_deref().map(|found| found == mode)
    }
}

/// How a context requirement reads against the live session.
#[cfg(feature = "script")]
enum PollState {
    Met,
    Missing,
    Unknown,
}

#[cfg(feature = "script")]
fn evaluate(requirement: ba_bl_ops::ContextRequirement, live: &LiveContext) -> PollState {
    use ba_bl_ops::ContextRequirement as Need;
    fn state(value: Option<bool>) -> PollState {
        match value {
            Some(true) => PollState::Met,
            Some(false) => PollState::Missing,
            None => PollState::Unknown,
        }
    }
    match requirement {
        Need::Always => PollState::Met,
        Need::ActiveObject => state(Some(live.active_name.is_some())),
        Need::EditableObject => match (live.active_name.is_some(), live.active_mode.as_deref()) {
            (false, _) => PollState::Missing,
            (true, Some("OBJECT" | "POSE")) => PollState::Met,
            (true, Some(_)) => PollState::Missing,
            (true, None) => PollState::Unknown,
        },
        Need::ObjectMode if live.can_switch_mode => PollState::Met,
        Need::ObjectMode => match live.mode_is("OBJECT") {
            Some(found) => state(Some(found)),
            None => PollState::Unknown,
        },
        Need::ActiveMesh => state(live.active_is("MESH")),
        Need::EditMesh => match (live.active_is("MESH"), live.mode_is("EDIT")) {
            (Some(false), _) | (_, Some(false)) => PollState::Missing,
            (Some(true), Some(true)) => PollState::Met,
            _ => PollState::Unknown,
        },
        Need::ActiveUvMesh => match (live.active_is("MESH"), live.uv_layers) {
            (Some(false), _) | (_, Some(false)) => PollState::Missing,
            (Some(true), Some(true)) => PollState::Met,
            _ => PollState::Unknown,
        },
        Need::ActiveRigidBody => state(live.rigid_body),
        Need::ActiveGreasePencil => state(live.active_is("GREASEPENCIL")),
        Need::ActiveArmature => state(live.active_is("ARMATURE")),
        Need::EditOrPoseArmature => match (live.active_is("ARMATURE"), live.active_mode.as_deref())
        {
            (Some(false), _) => PollState::Missing,
            (Some(true), Some("EDIT" | "POSE")) => PollState::Met,
            (Some(true), Some(_)) => PollState::Missing,
            _ => PollState::Unknown,
        },
        Need::PoseArmature => state(live.pose_mode()),
        Need::PoseSelectionSet => match (
            live.pose_mode(),
            live.selection_sets,
            live.active_selection_set,
        ) {
            (Some(false), _, _) => PollState::Missing,
            (_, Some(count), Some(index)) => state(Some(index >= 0 && (index as usize) < count)),
            _ => PollState::Unknown,
        },
        Need::ActiveConstraint => state(live.constraint),
        Need::ActiveLight => state(live.active_is("LIGHT")),
        // A world is necessary but not sufficient: stock's poll also needs a Volume link in the
        // world's EEVEE output node, which this probe does not read, so a world only rules the
        // failure out.
        Need::ActiveWorld => match live.world {
            Some(false) => PollState::Missing,
            _ => PollState::Unknown,
        },
        Need::EditableScene => state(live.editable_scene),
        Need::Selection => state(live.selected.map(|count| count > 0)),
        Need::Sequencer => state(live.sequence_editor),
        Need::SequencerStrip => match (live.sequence_editor, live.active_strip) {
            (Some(false), _) | (_, Some(false)) => PollState::Missing,
            (Some(true), Some(true)) => PollState::Met,
            _ => PollState::Unknown,
        },
        Need::FreestyleLineSet => state(live.freestyle_lineset),
        // Screen-context pointers (context.asset, context.id, context.animated_id,
        // context.nla_strip, the previous pose action): a headless session has no screen to set
        // them, and only a caller's context override can, so the live session cannot say.
        Need::AnimatedId
        | Need::ActiveNlaStrip
        | Need::ActiveAsset
        | Need::AssetBrowser
        | Need::ActionInContext
        | Need::PoseAsset
        | Need::PreviousPoseAction => PollState::Unknown,
        Need::GuiOnly => PollState::Unknown,
    }
}

/// Why the operator's poll() would fail in this session now, or null when it passes (or when
/// the session cannot tell). Read fresh on every describe: a scene edit changes the answer, so
/// it is never cached with the parameter metadata.
#[cfg(feature = "script")]
fn live_poll_error(engine: &BlenderEngine, spec: &ba_bl_ops::OpSpec) -> Value {
    if spec.context_requirement == ba_bl_ops::ContextRequirement::Always {
        return Value::Null;
    }
    let live = LiveContext::read(engine);
    match evaluate(spec.context_requirement, &live) {
        PollState::Missing => json!(format!(
            "Operator '{}' poll() needs {}; {}",
            spec.id,
            spec.context_requirement.needs(),
            live.summary()
        )),
        // "The session cannot tell" is not "the poll passes": the field is the reason the poll
        // would fail now, or null when it would pass. A requirement only a screen pointer
        // satisfies names the context override a caller passes; one the session could not read is
        // named as unverified, so a client never reads a missing poll_error as a promise.
        PollState::Unknown => match spec.context_requirement.override_needs() {
            Some(override_needs) => json!(format!(
                "Operator '{}' poll() needs {}; a headless session has no such context, so pass it as a context override: {}",
                spec.id,
                spec.context_requirement.needs(),
                override_needs
            )),
            None => json!(format!(
                "Operator '{}' poll() needs {}; this session could not verify it, so the poll may fail ({})",
                spec.id,
                spec.context_requirement.needs(),
                live.summary()
            )),
        },
        PollState::Met => Value::Null,
    }
}

/// The requirement's name, as schema.describe reports it.
#[cfg(feature = "script")]
fn requirement_name(requirement: ba_bl_ops::ContextRequirement) -> &'static str {
    use ba_bl_ops::ContextRequirement as Need;
    match requirement {
        Need::Always => "always",
        Need::ActiveObject => "active_object",
        Need::EditableObject => "editable_object",
        Need::ObjectMode => "object_mode",
        Need::ActiveMesh => "active_mesh",
        Need::EditMesh => "edit_mesh",
        Need::ActiveUvMesh => "active_uv_mesh",
        Need::ActiveRigidBody => "active_rigid_body",
        Need::ActiveGreasePencil => "active_grease_pencil",
        Need::ActiveArmature => "active_armature",
        Need::EditOrPoseArmature => "edit_or_pose_armature",
        Need::PoseArmature => "pose_armature",
        Need::PoseSelectionSet => "pose_selection_set",
        Need::ActiveConstraint => "active_constraint",
        Need::AnimatedId => "animated_id",
        Need::ActiveNlaStrip => "active_nla_strip",
        Need::ActiveAsset => "active_asset",
        Need::AssetBrowser => "asset_browser",
        Need::ActiveWorld => "active_world",
        Need::ActiveLight => "active_light",
        Need::EditableScene => "editable_scene",
        Need::Selection => "selection",
        Need::Sequencer => "sequencer",
        Need::SequencerStrip => "sequencer_strip",
        Need::FreestyleLineSet => "freestyle_line_set",
        Need::ActionInContext => "action_in_context",
        Need::PoseAsset => "pose_asset",
        Need::PreviousPoseAction => "previous_pose_action",
        Need::GuiOnly => "gui_only",
    }
}

/// schema.describe's operator payload for a native operator, in the same shape as the C++
/// introspection's (assemble_property): the RNA type, range, default and enum items, plus what
/// the table owns beyond RNA (dispatch, file I/O, context requirement). poll_error is filled in
/// from the live session at the call, not here.
#[cfg(feature = "script")]
fn native_operator_payload(spec: &ba_bl_ops::OpSpec) -> Value {
    use ba_bl_ops::PropKind;
    let parameters: Vec<Value> = spec
        .props
        .iter()
        .map(|prop| {
            let mut item = json!({
                "name": prop.name,
                "type": match prop.kind {
                    PropKind::Bool => "BOOLEAN",
                    PropKind::Int => "INT",
                    PropKind::Float => "FLOAT",
                    PropKind::String => "STRING",
                    PropKind::Enum => "ENUM",
                    PropKind::Collection => "COLLECTION",
                },
                "subtype": prop.subtype,
                "description": prop.description,
                "readonly": false,
                "animatable": false,
                "required": prop.is_required,
                "inherited_from": Value::Null,
                "default": native_default(&prop.default),
            });
            if prop.array_length > 1 {
                item["array_length"] = json!(prop.array_length);
            }
            if let Some(value) = prop.min {
                item["hard_min"] = json!(value);
            }
            if let Some(value) = prop.max {
                item["hard_max"] = json!(value);
            }
            if let Some(value) = prop.soft_min {
                item["soft_min"] = json!(value);
            }
            if let Some(value) = prop.soft_max {
                item["soft_max"] = json!(value);
            }
            if prop.kind == PropKind::Enum {
                item["enum"] = json!(prop.items.iter().map(|item| item.id).collect::<Vec<_>>());
            }
            item
        })
        .collect();
    json!({
        "kind": KIND_OPERATOR,
        "id": spec.id,
        "name": spec.label,
        "description": spec.description,
        "blender_version": ba_bl_ops::BLENDER_VERSION,
        "base": Value::Null,
        "headless_safe": spec.context_requirement.headless(),
        "poll_error": Value::Null,
        "dispatch": match spec.dispatch {
            ba_bl_ops::OpDispatch::Js => "js",
            ba_bl_ops::OpDispatch::Host => "host",
        },
        "requires_file_io": spec.requires_file_io,
        "context_requirement": requirement_name(spec.context_requirement),
        "parameters": parameters,
    })
}

fn operator_payload(raw: &Value) -> Value {
    let parameters: Vec<Value> = raw
        .get("parameters")
        .and_then(Value::as_array)
        .map(|parameters| parameters.iter().map(assemble_property).collect())
        .unwrap_or_default();
    json!({
        "kind": KIND_OPERATOR,
        "id": text(raw, "id"),
        "name": text(raw, "name"),
        "description": text(raw, "description"),
        "blender_version": text(raw, "blender_version"),
        "base": Value::Null,
        "headless_safe": flag(raw, "headless_safe"),
        "poll_error": nullable(raw, "poll_error"),
        "parameters": parameters,
    })
}

fn node_payload(raw: &Value, kind: &str) -> Value {
    let inputs: Vec<Value> = raw
        .get("inputs")
        .and_then(Value::as_array)
        .map(|sockets| sockets.iter().map(assemble_socket).collect())
        .unwrap_or_default();
    let outputs: Vec<Value> = raw
        .get("outputs")
        .and_then(Value::as_array)
        .map(|sockets| sockets.iter().map(assemble_socket).collect())
        .unwrap_or_default();
    let properties: Vec<Value> = raw
        .get("properties")
        .and_then(Value::as_array)
        .map(|properties| properties.iter().map(assemble_property).collect())
        .unwrap_or_default();
    json!({
        "kind": kind,
        "id": text(raw, "id"),
        "name": text(raw, "name"),
        "description": text(raw, "description"),
        "blender_version": text(raw, "blender_version"),
        "base": nullable(raw, "base"),
        "inputs": inputs,
        "outputs": outputs,
        "properties": properties,
    })
}

pub fn handle_describe(
    ctx: &mut CommandContext<'_>,
    params: &Value,
) -> Result<Value, CommandError> {
    let identifier = params.get("id").and_then(Value::as_str).unwrap_or("");
    if identifier.trim().is_empty() {
        return Err(CommandError::new(
            ErrorCode::ValidationError,
            "id must be a non-empty RNA struct, operator, node, modifier or constraint identifier",
        )
        .with_hint("Use schema.search to find one, e.g. {\"id\": \"ShaderNodeBsdfPrincipled\"}."));
    }
    let requested_kind = match params.get("kind") {
        None | Some(Value::Null) => None,
        Some(value) => match value.as_str() {
            Some(kind) if ALL_KINDS.contains(&kind) => Some(kind),
            _ => {
                return Err(CommandError::new(
                    ErrorCode::ValidationError,
                    "kind must be one of the schema oracle kinds",
                )
                .with_hint(format!("Use one of: {}", ALL_KINDS.join(", "))));
            }
        },
    };

    let (index, _, _) = load_index(ctx)?;
    let Some((resolved_id, kind)) = resolve(&index, identifier, requested_kind) else {
        return Err(not_found(&index, identifier, requested_kind));
    };
    // A native operator describes from its own table: full parameter schemas, no C++ round trip.
    // The table is the "script" feature's (bpy.ops is where these operators run), so a build
    // without it falls through to the C++ introspection, which has no such operator either.
    #[cfg(feature = "script")]
    if kind == KIND_OPERATOR
        && let Some(spec) = ba_bl_ops::find_spec(&resolved_id)
    {
        let cache_key = format!("{}:{}", kind, resolved_id);
        // Only the static parameter metadata is cached; poll_error depends on the scene, so it
        // is evaluated against the live session on every describe.
        let cached = lock_cache().describes.get(&cache_key).cloned();
        let mut payload = match cached {
            Some(payload) => payload,
            None => {
                let payload = native_operator_payload(spec);
                lock_cache().describes.insert(cache_key, payload.clone());
                payload
            }
        };
        payload["poll_error"] = live_poll_error(ctx.engine, spec);
        return Ok(payload);
    }
    let cache_key = format!("{}:{}", kind, resolved_id);
    if let Some(payload) = lock_cache().describes.get(&cache_key).cloned() {
        return Ok(payload);
    }

    let raw = adapter_introspect(
        ctx.engine,
        json!({"op": "describe", "id": resolved_id, "kind": kind}),
        DESCRIBE_TIMEOUT_MS,
    )?;
    if !raw.is_object() {
        return Err(CommandError::new(
            ErrorCode::InternalError,
            "schema introspection returned a non-object describe payload",
        ));
    }
    let payload = match kind {
        KIND_OPERATOR => operator_payload(&raw),
        node_kind if is_node_kind(node_kind) => node_payload(&raw, node_kind),
        _ => struct_payload(&raw, kind),
    };
    lock_cache().describes.insert(cache_key, payload.clone());
    Ok(payload)
}

pub fn register(reg: &mut HandlerRegistry) {
    reg.register("schema.search", handle_search);
    reg.register("schema.describe", handle_describe);
}
