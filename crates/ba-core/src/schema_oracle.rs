//! Frozen Blender 5.3.0 schema, captured twice from dev-83 (56e5abe), GPU
//! off, fresh session, script enabled. The index includes native operators;
//! describes are full command results keyed by explicit kind, even where a
//! node, modifier or constraint is also addressable as an RNA struct.
//! Operator polls describe that session. A live DOM can override just the poll.
//! See P-OB-1 for the differential test. To refresh, merge the native
//! operator labels, descriptions and headless flags into the live index,
//! dispatch every explicit kind and ID into a BTreeMap named `describes`,
//! then pack the compact serde_json object `{describes,index}` with the
//! encoder below. Sorting keys makes the snapshot independent of registry order.
use ba_protocol::{CommandError, ErrorCode};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;
use std::time::Instant;

const FRAME: &[u8] = include_bytes!("../data/blender_5_3_oracle.json.zst");
// RFC 8878 table 16: match length baselines (plus sentinel).
const ML: [usize; 54] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539, 131075,
];
// Only for the trusted include above. Our reproducible encoder uses raw
// blocks and single-match blocks with RLE symbol tables, no repeat offsets.
// This small profile keeps the schema independent of a system zstd library.
fn unpack() -> Vec<u8> {
    assert_eq!(&FRAME[..5], &[0x28, 0xb5, 0x2f, 0xfd, 0xa0]);
    let len = u32::from_le_bytes(FRAME[5..9].try_into().unwrap()) as usize;
    let mut bytes = Vec::with_capacity(len);
    let mut input = &FRAME[9..];
    loop {
        let header = u32::from_le_bytes([input[0], input[1], input[2], 0]);
        let (block, rest) = input[3..].split_at((header >> 3) as usize);
        input = rest;
        match header & 6 {
            0 => bytes.extend_from_slice(block),
            4 => {
                assert_eq!(&block[..4], &[0, 1, 0x54, 0]);
                let code = block[5] as usize;
                let span = ML[code + 1] - ML[code];
                let bits = block[6..]
                    .iter()
                    .rev()
                    .fold(0u64, |v, &b| v * 256 + b as u64);
                let count = ML[code] + (bits as usize & (span - 1));
                let offset = (bits / span as u64) as usize - 3;
                let start = bytes.len() - offset;
                for i in start..start + count {
                    bytes.push(bytes[i]);
                }
            }
            _ => unreachable!("invalid oracle block"),
        }
        if header & 1 != 0 {
            break;
        }
    }
    assert_eq!(bytes.len(), len);
    bytes
}

#[derive(Deserialize)]
struct Snapshot {
    index: RawIndex,
    describes: BTreeMap<String, Payload>,
}

// Avoid building thousands of unrelated property trees for a search or
// a single describe. Preserve float defaults with the CLI's round-trip
// parser; several RNA limits are exact f32::MAX promoted to f64.
#[derive(Deserialize)]
#[serde(transparent)]
struct Payload {
    raw: Box<serde_json::value::RawValue>,
    #[serde(skip)]
    parsed: OnceLock<Value>,
}
impl Payload {
    fn value(&self) -> &Value {
        self.parsed
            .get_or_init(|| serde_json::from_str(self.raw.get()).expect("embedded schema payload"))
    }
}

pub struct Oracle {
    index: OracleIndex,
    describes: BTreeMap<String, Payload>,
}

fn load() -> (&'static Oracle, f64, bool) {
    static CACHE: OnceLock<Oracle> = OnceLock::new();
    let mut elapsed = None;
    let oracle = CACHE.get_or_init(|| {
        let start = Instant::now();
        let snapshot: Snapshot =
            serde_json::from_slice(&unpack()).expect("embedded Blender 5.3 schema");
        let oracle = Oracle {
            index: OracleIndex::new(snapshot.index),
            describes: snapshot.describes,
        };
        elapsed = Some(start.elapsed().as_secs_f64() * 1000.);
        oracle
    });
    (oracle, elapsed.unwrap_or_default(), elapsed.is_none())
}

pub fn oracle() -> &'static Oracle {
    load().0
}
impl Oracle {
    pub fn entries(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.describes
            .iter()
            .map(|(key, value)| (key.as_str(), value.value()))
    }
    pub fn lookup(&self, kind: &str, id: &str) -> Option<&Value> {
        self.describes
            .get(&format!("{kind}:{id}"))
            .map(Payload::value)
    }
    pub fn struct_count(&self) -> usize {
        self.index.structs.len()
    }
}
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
fn trigram_key(window: &[u8]) -> u32 {
    ((window[0] as u32) << 16) | ((window[1] as u32) << 8) | window[2] as u32
}

impl OracleIndex {
    fn new(raw: RawIndex) -> Self {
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

pub fn search(params: &Value) -> Result<Value, CommandError> {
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

    let (oracle, build_ms, cached) = load();
    let index = &oracle.index;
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

pub fn describe(params: &Value) -> Result<Value, CommandError> {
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

    let oracle = oracle();
    let index = &oracle.index;
    if let Some(kind) = requested_kind
        && let Some(payload) = oracle.lookup(kind, identifier)
    {
        return Ok(payload.clone());
    }
    let Some((resolved_id, kind)) = resolve(index, identifier, requested_kind) else {
        return Err(not_found(index, identifier, requested_kind));
    };
    Ok(oracle
        .lookup(kind, &resolved_id)
        .expect("complete schema")
        .clone())
}
/// Use the current session's poll result for native (JS/host) operators.
/// `poll` receives the canonical ID and returns `None` when poll succeeds.
/// Like the command handler, this never caches a live poll in the index.
pub fn describe_with_poll(
    params: &Value,
    poll: impl FnOnce(&str) -> Option<String>,
) -> Result<Value, CommandError> {
    let mut result = describe(params)?;
    if result["kind"] == KIND_OPERATOR && result.get("dispatch").is_some() {
        let error = poll(result["id"].as_str().expect("native operator ID"));
        result["poll_error"] = json!(error);
    }
    Ok(result)
}

#[cfg(test)]
mod capture {
    use super::*;
    // Encode one RFC 8878 frame, raw literals and one RLE-coded sequence per
    // compressed block. No trained dictionary, host codec or encoder version.
    fn pack(data: &[u8]) -> Vec<u8> {
        fn block(out: &mut Vec<u8>, tag: u32, bytes: &[u8]) {
            out.extend_from_slice(&((bytes.len() as u32 * 8 + tag).to_le_bytes())[..3]);
            out.extend_from_slice(bytes);
        }
        let mut out = vec![0x28, 0xb5, 0x2f, 0xfd, 0xa0];
        out.extend((data.len() as u32).to_le_bytes());
        let mut seen = std::collections::HashMap::new();
        let mut start = 0;
        let mut i = 0;
        while i + 16 <= data.len() {
            let Some(prev) = seen.insert(&data[i..i + 16], i) else {
                i += 1;
                continue;
            };
            let n = data[i..]
                .iter()
                .zip(&data[prev..])
                .take(65535)
                .take_while(|(a, b)| a == b)
                .count();
            for raw in data[start..i].chunks(65536) {
                block(&mut out, 0, raw);
            }
            let offset = i - prev + 3;
            let ob = offset.ilog2();
            let code = ML.partition_point(|&b| b <= n) - 1;
            let mb = (ML[code + 1] - ML[code]).ilog2();
            let bits = ((offset as u64) << mb) | (n - ML[code]) as u64;
            let mut seq = vec![0, 1, 0x54, 0, ob as u8, code as u8];
            seq.extend_from_slice(&bits.to_le_bytes()[..((ob + mb) / 8 + 1) as usize]);
            block(&mut out, 4, &seq);
            for j in i + 1..(i + n).min(data.len() - 15) {
                seen.insert(&data[j..j + 16], j);
            }
            i += n;
            start = i;
        }
        for raw in data[start..].chunks(65536) {
            block(&mut out, 0, raw);
        }
        block(&mut out, 1, &[]);
        out
    }
    #[test]
    fn reproducible_capture() {
        let data = unpack();
        assert_eq!(
            blake3::hash(&data).to_hex().as_str(),
            "aa921b345b0c2c942d647e3a2369f761b6c0e01db3508154337e6be2aa29f508"
        );
        if cfg!(not(debug_assertions)) {
            assert_eq!(pack(&data), FRAME);
        }
    }
}
