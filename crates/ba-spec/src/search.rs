//! Command search for `ba search`: an exact command or MCP tool name is the one hit; otherwise
//! field-weighted BM25 over each command's name, category, summary and description, and
//! parameter names, with the query's words OR-ed and words sharing a prefix of four or more
//! letters matching at half weight (`frames` finds `frame`, `render` finds `renders`).

use crate::registry::SpecRegistry;
use crate::schema::CommandSpec;
use serde_json::Value;

/// At most this many hits.
pub const MAX_HITS: usize = 8;

const NAME_WEIGHT: f64 = 3.0;
const CATEGORY_WEIGHT: f64 = 2.0;
const TEXT_WEIGHT: f64 = 1.0;
const PARAM_WEIGHT: f64 = 0.3;
const PREFIX_FACTOR: f64 = 0.5;
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// The commands matching `query`, best first.
pub fn search<'a>(registry: &'a SpecRegistry, query: &str) -> Vec<&'a CommandSpec> {
    let trimmed = query.trim();
    let bare = trimmed
        .strip_prefix("tools.ba.")
        .or_else(|| trimmed.strip_prefix("ba."))
        .unwrap_or(trimmed);
    if let Some(spec) = registry
        .get(bare)
        .or_else(|| registry.get_by_mcp_name(bare))
        .or_else(|| registry.script_function(bare))
    {
        return vec![spec];
    }
    let terms = words(query);
    if terms.is_empty() {
        return Vec::new();
    }
    let documents: Vec<(&CommandSpec, [Vec<String>; 4])> = registry
        .all()
        .into_iter()
        .chain(registry.cli_aliases())
        .map(|spec| (spec, fields(spec)))
        .collect();
    let count = documents.len() as f64;
    let mut average = [0.0; 4];
    for (_, fields) in &documents {
        for (slot, field) in fields.iter().enumerate() {
            average[slot] += field.len() as f64 / count;
        }
    }
    let weights = [NAME_WEIGHT, CATEGORY_WEIGHT, TEXT_WEIGHT, PARAM_WEIGHT];
    let mut scored: Vec<(f64, &CommandSpec)> = documents
        .iter()
        .filter_map(|(spec, fields)| {
            let mut score = 0.0;
            for term in &terms {
                let containing = documents
                    .iter()
                    .filter(|(_, fields)| {
                        fields
                            .iter()
                            .flatten()
                            .any(|word| matches(term, word) > 0.0)
                    })
                    .count() as f64;
                if containing == 0.0 {
                    continue;
                }
                let idf = ((count - containing + 0.5) / (containing + 0.5) + 1.0).ln();
                let mut frequency = 0.0;
                for (slot, field) in fields.iter().enumerate() {
                    let tf: f64 = field.iter().map(|word| matches(term, word)).sum();
                    if tf > 0.0 {
                        let norm = 1.0 - B + B * field.len() as f64 / average[slot].max(1.0);
                        frequency += weights[slot] * tf / norm;
                    }
                }
                score += idf * frequency / (K1 + frequency);
            }
            (score > 0.0).then_some((score, *spec))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
    scored
        .into_iter()
        .take(MAX_HITS)
        .map(|(_, spec)| spec)
        .collect()
}

/// The command names closest to `query` when nothing matches it: by shared letter trigrams
/// with the name's words and category, at most five.
pub fn nearest(registry: &SpecRegistry, query: &str) -> Vec<String> {
    let query_grams = trigrams(&words(query).join(" "));
    let mut scored: Vec<(usize, &str)> = registry
        .all()
        .into_iter()
        .map(|spec| {
            let grams = trigrams(&format!(
                "{} {}",
                spec.name.replace(['.', '_'], " "),
                spec.category
            ));
            (
                query_grams
                    .iter()
                    .filter(|gram| grams.contains(gram))
                    .count(),
                spec.name.as_str(),
            )
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    scored
        .into_iter()
        .take(5)
        .map(|(_, name)| name.to_string())
        .collect()
}

/// 1 for the same word, [`PREFIX_FACTOR`] when one starts with the other and the shorter has
/// four or more letters, else 0.
fn matches(term: &str, word: &str) -> f64 {
    if term == word {
        return 1.0;
    }
    let (short, long) = if term.len() <= word.len() {
        (term, word)
    } else {
        (word, term)
    };
    if short.len() >= 4 && long.starts_with(short) {
        PREFIX_FACTOR
    } else {
        0.0
    }
}

/// Name words, category, summary + description words, parameter names.
fn fields(spec: &CommandSpec) -> [Vec<String>; 4] {
    let params = spec
        .params_schema
        .get("properties")
        .and_then(Value::as_object)
        .map(|properties| properties.keys().flat_map(|key| words(key)).collect())
        .unwrap_or_default();
    [
        words(&spec.name),
        words(&spec.category),
        words(&format!("{} {}", spec.summary, spec.description)),
        params,
    ]
}

/// Lowercase alphanumeric words; `.` and `_` separate words too (scene.object_inspect).
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

fn trigrams(text: &str) -> Vec<String> {
    let mut grams = Vec::new();
    for word in text.split_whitespace() {
        let chars: Vec<char> = format!(" {word} ").chars().collect();
        for window in chars.windows(3) {
            grams.push(window.iter().collect());
        }
    }
    grams
}
