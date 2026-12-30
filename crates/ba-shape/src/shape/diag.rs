//! Structured, self-teaching diagnostics with Damerau-Levenshtein matching.
use anyhow::{Error, anyhow};

/// Optimal string alignment (restricted Damerau-Levenshtein) distance.
pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.to_ascii_lowercase().chars().collect();
    let b: Vec<char> = b.to_ascii_lowercase().chars().collect();
    let (n, m) = (a.len(), b.len());
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut prev2 = vec![0usize; m + 1];
    let mut prev1: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for i in 1..=n {
        curr[0] = i;
        for j in 1..=m {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (prev1[j] + 1).min(curr[j - 1] + 1).min(prev1[j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(prev2[j - 2] + 1);
            }
            curr[j] = best;
        }
        std::mem::swap(&mut prev2, &mut prev1);
        std::mem::swap(&mut prev1, &mut curr);
    }
    prev1[m]
}

/// Return up to `limit` closest candidates normalized for case and underscores.
pub fn nearest<'a>(input: &str, candidates: &[&'a str], limit: usize) -> Vec<&'a str> {
    let norm = |s: &str| {
        s.chars()
            .filter(|c| !matches!(c, '_' | '-' | ' '))
            .map(|c| c.to_ascii_lowercase())
            .collect::<String>()
    };
    let needle = norm(input);
    if needle.is_empty() {
        return Vec::new();
    }
    let max_dist = (needle.len() / 2).clamp(2, 5);
    let allow_sub = needle.len() >= 3;
    let mut scored: Vec<(usize, &str)> = candidates
        .iter()
        .copied()
        .filter_map(|cand| {
            let nc = norm(cand);
            let d = edit_distance(&needle, &nc);
            (d <= max_dist || (allow_sub && nc.contains(&needle))).then_some((d, cand))
        })
        .collect();
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored.into_iter().take(limit).map(|(_, s)| s).collect()
}

/// `message, got X | fix: what to pass; such as an example`.
pub(crate) fn err(message: impl AsRef<str>, got: Option<&str>, help: impl AsRef<str>, fix: Option<&str>) -> Error {
    let mut out = message.as_ref().replace('\n', " ");
    if let Some(g) = got {
        out.push_str(&format!(", got {g}"));
    }
    let help = help.as_ref().replace('\n', " ");
    let example = fix.map(|f| format!("such as {}", f.replace('\n', " ")));
    let advice: Vec<String> = [Some(help).filter(|h| !h.is_empty()), example].into_iter().flatten().collect();
    if !advice.is_empty() {
        out.push_str(&format!(" | fix: {}", advice.join(", ")));
    }
    anyhow!(out)
}

pub(crate) fn unknown(kind: &str, got: &str, valid: &[&str], fix_fmt: impl Fn(&str) -> String) -> Error {
    let fix = nearest(got, valid, 1).first().map(|h| fix_fmt(h));
    err(
        format!("{kind} \"{got}\" does not exist"),
        None,
        format!("use one of {}", valid.join(", ")),
        fix.as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_ranks_transpositions_and_typos() {
        let presets = ["brass", "brushed_brass", "bronze", "walnut", "chrome"];
        assert_eq!(nearest("brazz", &presets, 3)[0], "brass");
        assert_eq!(nearest("brushedbrass", &presets, 3)[0], "brushed_brass");
        assert_eq!(nearest("chorme", &presets, 3)[0], "chrome");
    }
}