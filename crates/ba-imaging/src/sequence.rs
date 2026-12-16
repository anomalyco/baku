//! Shared filename rules for disk review and edit intake.
use std::{
    fs,
    path::{Component, Path, PathBuf},
};

/// Frame number in a file name: the last run of digits in its stem (frame_0012.png -> 12).
pub fn frame_from_file_name(path: &Path) -> Option<i32> {
    let stem = path.file_stem()?.to_str()?;
    let end = stem.rfind(|c: char| c.is_ascii_digit())? + 1;
    let start = stem[..end]
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |i| i + 1);
    stem[start..end].parse().ok()
}

/// Shell-style match of a file name against a pattern with '*' and '?'.
pub fn wildcard_match(pattern: &str, name: &str) -> bool {
    let (p, n): (Vec<char>, Vec<char>) = (pattern.chars().collect(), name.chars().collect());
    let (mut pi, mut ni) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ni < n.len() {
        if pi < p.len() && (p[pi] == '?' || (p[pi] != '*' && p[pi] == n[ni])) {
            pi += 1;
            ni += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ni));
            pi += 1;
        } else if let Some((sp, sn)) = star {
            pi = sp + 1;
            ni = sn + 1;
            star = Some((sp, sn + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|c| *c == '*')
}

/// Expand '*' and '?' one path component at a time. Use the same frame-number
/// convention as edit intake, breaking ties by path rather than read_dir order.
pub fn expand_checked(
    pattern: &str,
    check: impl Fn(&Path) -> Result<(), String>,
) -> Result<Vec<PathBuf>, String> {
    if !pattern.contains(['*', '?']) {
        return Ok(vec![pattern.into()]);
    }
    let mut paths = vec![PathBuf::new()];
    let mut components = Path::new(pattern).components().peekable();
    while let Some(component) = components.next() {
        let part = component.as_os_str().to_string_lossy();
        // A Windows verbatim path's `\\?\` prefix is not a glob.
        if !matches!(component, Component::Normal(_)) || !part.contains(['*', '?']) {
            for p in &mut paths {
                p.push(component);
            }
            continue;
        }
        let mut next = Vec::new();
        for base in paths {
            let dir = if base.as_os_str().is_empty() {
                Path::new(".")
            } else {
                &base
            };
            let error = |e| format!("{}: {e}", dir.display());
            check(dir)?;
            for entry in fs::read_dir(dir).map_err(error)? {
                let name = entry.map_err(error)?.file_name();
                if wildcard_match(&part, &name.to_string_lossy()) {
                    let path = base.join(name);
                    check(&path)?;
                    if components.peek().is_none() || path.is_dir() {
                        next.push(path);
                    }
                }
            }
        }
        paths = next;
    }
    for p in &paths {
        check(p)?;
    }
    paths.retain(|p| p.is_file());
    if paths.is_empty() {
        return Err(format!("no images matched '{pattern}'"));
    }
    paths.sort_by_cached_key(|p| (frame_from_file_name(p), p.clone()));
    Ok(paths)
}
