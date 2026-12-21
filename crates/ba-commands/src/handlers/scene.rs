//! The `problems` block commands attach to a result. The scene commands themselves are
//! `crate::native_core_ops::scene`.

use serde_json::{Value, json};

/// The `problems` block of a result: counts by severity and up to 3 of the most severe, those
/// with a fix first; None when there are none.
pub(crate) fn problems(mut issues: Vec<Value>, more: Option<&str>) -> Option<Value> {
    if issues.is_empty() {
        return None;
    }
    let rank = |issue: &Value| match issue["severity"].as_str() {
        Some("error") => 0,
        Some("warning") => 1,
        _ => 2,
    };
    issues.sort_by_key(|issue| (rank(issue), issue.get("fix_hint").is_none()));
    let count = |r: u8| issues.iter().filter(|i| rank(i) == r).count();
    let (errors, warnings, info) = (count(0), count(1), count(2));
    // Notes (info) only lead when there is nothing worse.
    let shown = if errors + warnings > 0 {
        errors + warnings
    } else {
        info
    };
    let mut block = json!({
        "errors": errors,
        "warnings": warnings,
        "info": info,
        "top": issues.iter().take(shown.min(3)).collect::<Vec<_>>(),
    });
    if let Some(more) = more {
        block["more"] = json!(more);
    }
    Some(block)
}
