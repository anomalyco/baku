//! Scope render visibility to the local render using an owned `NativeEngine`
//! checkpoint so callers restore exact visibility on exit (including errors).
use super::{invalid, wildcard_match};
use ba_data_abi::blend::scene::ObjectType;
use ba_core::dom::{Checkpoint, Kind, NativeEngine};
use ba_core::engine_abi::{CommandError, ErrorCode};
use serde_json::Value;

fn geometry(kind: &str) -> bool {
    matches!(
        kind,
        "MESH"
            | "CURVE"
            | "CURVES"
            | "SURFACE"
            | "FONT"
            | "VOLUME"
            | "META"
            | "GPENCIL"
            | "GREASEPENCIL"
            | "POINTCLOUD"
    )
}

fn select(patterns: &[Value], objects: &[(String, bool)]) -> Result<Vec<bool>, CommandError> {
    let mut selected = vec![false; objects.len()];
    let missing = |what: &str| {
        invalid(
            format!("isolate: {what}"),
            format!(
                "Choose render geometry by name or * / ? pattern. Available objects: {}",
                objects
                    .iter()
                    .take(64)
                    .map(|(n, _)| n.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    };
    for pattern in patterns {
        let pattern = pattern
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| missing("expected nonempty names"))?;
        let mut found = false;
        for ((name, is_geom), keep) in objects.iter().zip(&mut selected) {
            if wildcard_match(pattern, name) {
                found = true;
                *keep |= is_geom;
            }
        }
        if !found && !pattern.contains(['*', '?']) {
            return Err(missing(&format!("no scene object named '{pattern}'")));
        }
    }
    if !selected.contains(&true) {
        return Err(missing("no matching geometry"));
    }
    Ok(selected)
}

fn failed(why: impl std::fmt::Display) -> CommandError {
    CommandError::new(ErrorCode::BlenderError, format!("Render isolation: {why}"))
}

pub(super) struct IsolateGuard {
    checkpoint: Option<Checkpoint>,
    pub targets: Vec<String>,
}

impl IsolateGuard {
    pub fn apply(eng: &mut NativeEngine, params: &Value) -> Result<Option<Self>, CommandError> {
        let Some(patterns) = params.get("isolate") else {
            return Ok(None);
        };
        if patterns.is_null() {
            return Ok(None);
        }
        let patterns = patterns
            .as_array()
            .ok_or_else(|| invalid("Expected an isolate array", "Pass isolate:[\"Cube\"]."))?;
        let objects = eng.items(Kind::Object);
        let mut names = Vec::with_capacity(objects.len());
        for &h in &objects {
            let v = eng.value(h).map_err(failed)?;
            let kind = ObjectType::from_raw(v.int("type") as i16).as_str();
            names.push((v.id_name().to_owned(), geometry(kind)));
        }
        let selected = select(patterns, &names)?;
        let checkpoint = eng.checkpoint();
        let mut targets = Vec::new();
        for ((handle, (name, is_geom)), keep) in objects.into_iter().zip(names).zip(selected) {
            if !is_geom {
                continue;
            }
            if keep {
                targets.push(name);
            }
            let hidden = eng
                .get_json(handle, "hide_render")
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if hidden == keep
                && let Err(err) = eng.set_bool(handle, "hide_render", !keep)
            {
                let _ = eng.restore(&checkpoint);
                return Err(failed(err));
            }
        }
        if crate::handlers::jobs::is_cancelled() {
            let _ = eng.restore(&checkpoint);
            return Err(super::cancelled_render());
        }
        Ok(Some(Self {
            checkpoint: Some(checkpoint),
            targets,
        }))
    }

    pub fn restore(mut self, eng: &mut NativeEngine) {
        if let Some(cp) = self.checkpoint.take()
            && let Err(err) = eng.restore(&cp)
        {
            eprintln!("[baku] restoring render visibility: {err}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn matching_is_a_union_but_misspelled_literals_always_fail() {
        let names = [
            ("A1".into(), true),
            ("A2".into(), true),
            ("Cam".into(), false),
        ];
        assert_eq!(
            select(&[json!("A?"), json!("A1")], &names).unwrap(),
            [true, true, false]
        );
        for patterns in [
            vec![json!("A*"), json!("bad")],
            vec![json!("Z*")],
            vec![json!("Cam")],
            vec![],
        ] {
            assert!(
                select(&patterns, &names)
                    .unwrap_err()
                    .fix_hint
                    .unwrap()
                    .contains("A2")
            );
        }
        for kind in ["LIGHT", "CAMERA", "EMPTY", "ARMATURE"] {
            assert!(!geometry(kind));
        }
    }
}